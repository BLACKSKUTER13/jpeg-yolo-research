"""Prepare review annotations and run the paired JPEG detection experiment."""

import argparse
import csv
import hashlib
import io
import json
import tempfile
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from pilot import JPEG_QUALITIES, PREDICT_OPTIONS, RESEARCH, WEIGHTS, YOLO, decode_image, save_image

CLASSES = ("book", "cell phone", "cup")
AP_CONFIDENCE = 0.001
REVIEW_CONFIDENCE = 0.15
DISPLAY_CONFIDENCE = 0.25
VARIANTS = {"original": None, **{f"q{quality:02}": quality for quality in JPEG_QUALITIES}}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def sources(data_dir):
    paths = sorted(
        (path for path in (data_dir / "originals").glob("*")
         if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}),
        key=lambda path: path.name.casefold(),
    )
    if not paths:
        raise ValueError(f"No JPG or PNG files in {data_dir / 'originals'}")
    if len({path.stem.casefold() for path in paths}) != len(paths):
        raise ValueError("Original filenames must have distinct stems, ignoring case and extension.")
    hashes = {path.stem: digest(path.read_bytes()) for path in paths}
    if len(set(hashes.values())) != len(paths):
        raise ValueError("Identical original files found. Keep one copy of each original.")
    return paths, hashes


def read_original(path, expected_hash):
    data = path.read_bytes()
    if digest(data) != expected_hash:
        raise ValueError(f"{path.name}: original changed after the initial scan.")
    with Image.open(io.BytesIO(data)) as original:
        image = np.asarray(ImageOps.exif_transpose(original).convert("RGB"))
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR), len(data)


def load_detector(name):
    path = RESEARCH / "weights" / name
    if not path.is_file():
        raise ValueError(f"Missing official weights: {path}")
    model = YOLO(path)
    class_ids = [next((index for index, label in model.names.items() if label == name), None)
                 for name in CLASSES]
    if None in class_ids or model.task != "detect":
        raise ValueError(f"{path.name} must be a detector supporting all classes {CLASSES}.")
    mapping = dict(zip(class_ids, range(len(CLASSES)), strict=True))
    metadata = {
        "model": path.stem,
        "weights_sha256": digest(path.read_bytes()),
        "coco_indices": dict(zip(CLASSES, class_ids, strict=True)),
        "end_to_end": bool(getattr(model.model, "end2end", False)),
    }
    print(f"{path.stem}: {metadata['coco_indices']}, end_to_end={metadata['end_to_end']}")
    return model, mapping, metadata


def predict(model, mapping, image, device, confidence):
    options = dict(PREDICT_OPTIONS, device=device, classes=list(mapping), conf=confidence,
                   project=str(RESEARCH / "data" / "predict"), name="tmp", exist_ok=True, save=False)
    result = model.predict(image, **options)[0]
    boxes = result.boxes.cpu()
    return [
        (mapping[int(coco_id)], score, (x1, y1, x2 - x1, y2 - y1))
        for coco_id, score, (x1, y1, x2, y2) in
        zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True)
        if x1 < x2 and y1 < y2
    ]


def suggest(data_dir, paths, hashes, device):
    review = data_dir / "review"
    review.mkdir(parents=True, exist_ok=True)
    pending = []
    for path in paths:
        annotation = review / f"{path.stem}.json"
        if not annotation.is_file():
            pending.append(path)
        elif json.loads(annotation.read_bytes()).get("source_sha256") != hashes[path.stem]:
            raise ValueError(f"{path.name}: existing review belongs to a different source. Use a new filename.")
        elif not (review / f"{path.stem}.png").is_file():
            raise ValueError(f"{path.name}: corresponding review PNG is missing.")
    if pending:
        model, mapping, _ = load_detector(WEIGHTS[0])
    for path in pending:
        image, _ = read_original(path, hashes[path.stem])
        image_path = review / f"{path.stem}.png"
        save_image(image_path, image)
        boxes = predict(model, mapping, image, device, REVIEW_CONFIDENCE)
        write_json(image_path.with_suffix(".json"), {
            "version": "6.3.0",
            "flags": {"reviewed": False},
            "shapes": [
                {"label": CLASSES[category], "points": [[x, y], [x + w, y + h]],
                 "group_id": None, "shape_type": "rectangle", "flags": {}}
                for category, _, (x, y, w, h) in boxes
            ],
            "imagePath": image_path.name,
            "imageData": None,
            "imageHeight": image.shape[0],
            "imageWidth": image.shape[1],
            "source_sha256": hashes[path.stem],
            "review_png_sha256": digest(image_path.read_bytes()),
        })
    print(f"Review in {review}. New files: {len(pending)}. Total originals: {len(paths)}.")


def export_labels(data_dir, paths, hashes):
    review = data_dir / "review"
    labels = data_dir / "labels"
    exported = {}
    for path in paths:
        image_id = path.stem
        annotation_path = review / f"{image_id}.json"
        png = review / f"{image_id}.png"
        if not annotation_path.is_file() or not png.is_file():
            raise ValueError(f"{path.name}: run suggest before reviewing.")
        raw = annotation_path.read_bytes()
        annotation = json.loads(raw)
        if annotation.get("flags", {}).get("reviewed") is not True:
            raise ValueError(f"{path.name}: mark reviewed in Labelme and save.")
        if (annotation.get("source_sha256") != hashes[image_id]
                or annotation.get("review_png_sha256") != digest(png.read_bytes())
                or annotation.get("imagePath") != png.name):
            raise ValueError(f"{path.name}: review image or source has changed.")
        image = decode_image(png.read_bytes())
        height, width = image.shape[:2]
        if (width, height) != (annotation.get("imageWidth"), annotation.get("imageHeight")):
            raise ValueError(f"{path.name}: inconsistent review dimensions.")
        lines = []
        for shape in annotation["shapes"]:
            if shape["label"] not in CLASSES or shape["shape_type"] != "rectangle":
                raise ValueError(f"{path.name}: use rectangles and labels from {CLASSES}.")
            (a, b), (c, d) = shape["points"]
            x1, x2 = sorted((a, c))
            y1, y2 = sorted((b, d))
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"{path.name}: rectangle is empty or outside the image.")
            geometry = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                        (x2 - x1) / width, (y2 - y1) / height)
            lines.append(f"{CLASSES.index(shape['label'])} " + " ".join(map(str, geometry)) + "\n")
        label_data = "".join(lines).encode("ascii")
        exported[image_id] = (label_data, {
            "source_sha256": hashes[image_id], "review_sha256": digest(raw),
            "labels_sha256": digest(label_data), "width": width, "height": height,
        })
    labels.mkdir(parents=True, exist_ok=True)
    for image_id, (label_data, _) in exported.items():
        (labels / f"{image_id}.txt").write_bytes(label_data)
    write_json(labels / "reviewed.json", {image_id: info for image_id, (_, info) in exported.items()})
    print(f"Exported {len(exported)} manually reviewed YOLO label files to {labels}")


def load_ground_truth(data_dir, paths, hashes):
    label_dir = data_dir / "labels"
    manifest = label_dir / "reviewed.json"
    if not manifest.is_file():
        raise ValueError("No reviewed labels. Complete manual review and run approve.")
    approved = json.loads(manifest.read_bytes())
    images, boxes = [], []
    for index, path in enumerate(paths, 1):
        image_id = path.stem
        review = data_dir / "review" / f"{image_id}.json"
        label = label_dir / f"{image_id}.txt"
        info = approved.get(image_id, {})
        if (info.get("source_sha256") != hashes[image_id] or not review.is_file()
                or digest(review.read_bytes()) != info.get("review_sha256") or not label.is_file()):
            raise ValueError(f"{path.name}: reviewed labels missing or outdated. Run approve again.")
        label_data = label.read_bytes()
        if digest(label_data) != info["labels_sha256"]:
            raise ValueError(f"{path.name}: exported labels changed. Edit in Labelme and run approve.")
        width, height = info["width"], info["height"]
        images.append({"id": index, "file_name": path.name, "width": width, "height": height})
        for line in label_data.decode("ascii").splitlines():
            category, *coords = line.split()
            cx, cy, w, h = map(float, coords)
            box = [(cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height]
            boxes.append({"id": len(boxes) + 1, "image_id": index, "category_id": int(category) + 1,
                          "bbox": box, "area": box[2] * box[3], "iscrowd": 0})
    return images, boxes


def split_groups(path, original_ids):
    groups = {"all": list(range(1, len(original_ids) + 1))}
    if path is None:
        return groups
    groups.update(selection=[], check=[])
    assignments = {}
    scene_splits = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"image_id", "split", "scene_id"} <= set(reader.fieldnames or []):
            raise ValueError("Split CSV needs image_id, split, scene_id.")
        for row in reader:
            image_id, split, scene = row["image_id"], row["split"], row["scene_id"]
            if image_id in assignments or split not in ("selection", "check") or not scene:
                raise ValueError(f"Invalid or duplicate split assignment for {image_id}.")
            if scene_splits.setdefault(scene, split) != split:
                raise ValueError(f"Scene {scene} occurs in both subsets.")
            assignments[image_id] = split
    if set(assignments) != set(original_ids) or set(assignments.values()) != {"selection", "check"}:
        raise ValueError("Assign every original once and include both selection and check.")
    for index, image_id in enumerate(original_ids, 1):
        groups[assignments[image_id]].append(index)
    return groups


def evaluate(images, annotations, detections, image_ids):
    categories = [{"id": index, "name": label} for index, label in enumerate(CLASSES, 1)]
    with redirect_stdout(io.StringIO()):
        ground_truth = COCO()
        ground_truth.dataset = {"images": images, "annotations": annotations, "categories": categories}
        ground_truth.createIndex()
        if detections:
            results = ground_truth.loadRes([row.copy() for row in detections])
        else:
            results = COCO()
            results.dataset = {"images": images, "annotations": [], "categories": categories}
            results.createIndex()
        evaluator = COCOeval(ground_truth, results, "bbox")
        evaluator.params.imgIds = image_ids
        evaluator.evaluate()
        evaluator.accumulate()
    # COCO precision axes: IoU, recall, class, area range, max detections.
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    counts = Counter(box["category_id"] for box in annotations if box["image_id"] in image_ids)
    rows = []
    for name, scores, count in [
        ("all", precision, sum(counts.values())),
        *((name, precision[:, :, i], counts[i + 1]) for i, name in enumerate(CLASSES)),
    ]:
        at_50 = scores[0][scores[0] >= 0]
        valid = scores[scores >= 0]
        rows.append({"class": name, "gt_count": count,
                     "ap50": float(at_50.mean()) if at_50.size else None,
                     "ap50_95": float(valid.mean()) if valid.size else None})
    return rows


def run_experiment(args, paths, hashes, device):
    groups = split_groups(args.splits, [path.stem for path in paths])
    if not args.inference_only:
        images, annotations = load_ground_truth(args.data_dir, paths, hashes)
    detectors = [load_detector(name) for name in WEIGHTS]
    results = args.output_dir or RESEARCH / "results"
    results.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="experiment-", dir=results))
    for folder in ("jpeg", "detections", "metrics", "plots", "visualizations"):
        (output / folder).mkdir()
    for variant in VARIANTS:
        if variant != "original":
            (output / "jpeg" / variant).mkdir()
    print(f"Device: {device}. Output: {output}", flush=True)

    sizes, counts, predictions = [], [], []
    coco_predictions = {(info["model"], variant): [] for _, _, info in detectors for variant in VARIANTS}
    for index, path in enumerate(paths, 1):
        original, original_size = read_original(path, hashes[path.stem])
        height, width = original.shape[:2]
        if not args.inference_only and (width, height) != (images[index - 1]["width"], images[index - 1]["height"]):
            raise ValueError(f"{path.name}: source dimensions do not match approved labels.")
        for variant, quality in VARIANTS.items():
            image, size = original, original_size
            if quality is not None:
                jpeg = output / "jpeg" / variant / f"{path.stem}.jpg"
                save_image(jpeg, original, [
                    cv2.IMWRITE_JPEG_QUALITY, quality,
                    cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420,
                ])
                encoded = jpeg.read_bytes()
                image, size = decode_image(encoded), len(encoded)
                if image.shape != original.shape:
                    raise ValueError(f"{jpeg}: JPEG geometry changed.")
            row = {"image_id": path.stem, "source_file": path.name,
                   "source_sha256": hashes[path.stem], "variant": variant,
                   "jpeg_quality": quality, "file_bytes": size, "width": width, "height": height}
            sizes.append(row)
            for model, mapping, info in detectors:
                model_name = info["model"]
                boxes = predict(model, mapping, image, device, AP_CONFIDENCE)
                counts.append(dict(row, model=model_name, detections_count=len(boxes)))
                if index <= args.examples:
                    preview = image.copy()
                for category, score, (x, y, w, h) in boxes:
                    predictions.append(dict(row, model=model_name, class_id=category,
                                            class_name=CLASSES[category], confidence=score,
                                            x1=x, y1=y, x2=x + w, y2=y + h))
                    coco_predictions[model_name, variant].append({
                        "image_id": index, "category_id": category + 1, "score": score,
                        "bbox": [x, y, w, h],
                    })
                    if index <= args.examples and score >= DISPLAY_CONFIDENCE:
                        top_left = (round(x), round(y))
                        cv2.rectangle(preview, top_left, (round(x + w), round(y + h)), (40, 220, 110), 2)
                        cv2.putText(preview, f"{CLASSES[category]} {score:.2f}", (round(x), max(16, round(y) - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 110), 2, cv2.LINE_AA)
                if index <= args.examples:
                    directory = output / "visualizations" / path.stem / model_name
                    directory.mkdir(parents=True, exist_ok=True)
                    save_image(directory / f"{variant}.png", preview)
        print(f"[{index}/{len(paths)}] {path.name}", flush=True)

    columns = list(sizes[0])
    write_csv(output / "sizes.csv", columns, sizes)
    write_csv(output / "detections" / "counts.csv", columns + ["model", "detections_count"], counts)
    write_csv(output / "detections" / "predictions.csv",
              columns + ["model", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"],
              predictions)
    if not args.inference_only:
        metrics = []
        for (model, variant), detections in coco_predictions.items():
            for split, image_ids in groups.items():
                for row in evaluate(images, annotations, detections, image_ids):
                    metrics.append(dict(model=model, variant=variant, jpeg_quality=VARIANTS[variant],
                                        split=split, n_originals=len(image_ids), **row))
        write_csv(output / "metrics" / "ap.csv", list(metrics[0]), metrics)
        write_json(output / "metrics" / "ground_truth.json", {"images": images, "annotations": annotations,
                                                                "classes": CLASSES})
    write_json(output / "run.json", {
        "device": device, "original_count": len(paths), "jpeg_count": len(paths) * len(JPEG_QUALITIES),
        "inference_only": args.inference_only, "classes": CLASSES,
        "jpeg_sampling": "4:2:0", "variants": VARIANTS, "predict_options": dict(PREDICT_OPTIONS, conf=AP_CONFIDENCE),
        "visualization_confidence": DISPLAY_CONFIDENCE, "coco_max_detections_per_class": 100,
        "models": [info for _, _, info in detectors],
        "split_image_ids": {split: [paths[index - 1].stem for index in ids] for split, ids in groups.items()},
    })
    print(f"Completed {len(paths)} originals, {len(sizes) - len(paths)} JPEG files, {len(counts)} model/image pairs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("suggest", "approve", "run"))
    parser.add_argument("--data-dir", type=Path, default=RESEARCH / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto")
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--splits", type=Path, help="Optional CSV with image_id,split,scene_id")
    parser.add_argument("--inference-only", action="store_true", help="Technical run without AP")
    args = parser.parse_args()
    if args.examples < 0:
        parser.error("--examples must be non-negative.")
    device = "cuda:0" if args.device == "auto" and torch.cuda.is_available() else "cpu"
    try:
        paths, hashes = sources(args.data_dir)
        if args.command == "suggest":
            suggest(args.data_dir, paths, hashes, device)
        elif args.command == "approve":
            export_labels(args.data_dir, paths, hashes)
        else:
            run_experiment(args, paths, hashes, device)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
