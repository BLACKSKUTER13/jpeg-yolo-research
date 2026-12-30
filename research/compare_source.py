"""Compare repeat JPEG encodings with the camera files at matched object level."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from diagnostics import match, read, write


MODELS = ("yolo11n", "yolo26n")
THRESHOLDS = (0.10, 0.25, 0.50)


def compare(run, out):
    meta = json.loads((run / "run.json").read_bytes())
    gt = json.loads((run / "metrics/ground_truth.json").read_bytes())
    names = {im["id"]: Path(im["file_name"]).stem for im in gt["images"]}
    boxes = defaultdict(list)
    for anno in gt["annotations"]:
        x, y, w, h = anno["bbox"]
        boxes[names[anno["image_id"]]].append((anno["category_id"] - 1, x, y, x + w, y + h))

    preds = defaultdict(list)
    for row in read(run / "detections/predictions.csv"):
        preds[row["model"], row["variant"], row["image_id"]].append(row)
    variants = [v for v, q in meta["variants"].items() if q is not None]
    summary = []
    details = []
    balance = []
    for split in ("selection", "check", "all", "check49"):
        ids = meta["split_image_ids"][split]
        expected = defaultdict(set)
        for row in read(run / split / "objects.csv"):
            if int(row["detected"]):
                expected[row["model"], row["variant"]].add((row["image_id"], int(row["object_id"])))
        for threshold in THRESHOLDS:
            hits = {}
            false_positives = {}
            for model in MODELS:
                for variant in ["original", *variants]:
                    found = set()
                    extra = 0
                    for name in ids:
                        matches, unmatched = match(boxes[name], preds[model, variant, name], threshold)
                        extra += len(unmatched)
                        found.update((name, i + 1) for i in matches)
                    if threshold == 0.25 and found != expected[model, variant]:
                        raise ValueError(f"Object mismatch: {split} {model} {variant}")
                    hits[model, variant] = found
                    false_positives[model, variant] = extra
                if threshold == 0.25:
                    original = hits[model, "original"]
                    for variant in ["original", *variants]:
                        current = hits[model, variant]
                        balance.append(dict(
                            split=split, model=model, variant=variant, original=len(original),
                            correct=len(current), retained=len(original & current),
                            lost=len(original - current), gained=len(current - original),
                            false_positives=false_positives[model, variant]))

            # Eligibility is fixed before looking at any repeat encoding.
            a, b = MODELS
            common = hits[a, "original"] & hits[b, "original"]
            for variant in variants:
                loss_a = common - hits[a, variant]
                loss_b = common - hits[b, variant]
                summary.append(dict(
                    split=split, confidence=threshold, variant=variant, common=len(common),
                    both_retained=len(common - loss_a - loss_b),
                    missed_only_11n=len(loss_a - loss_b), missed_only_26n=len(loss_b - loss_a),
                    missed_by_both=len(loss_a & loss_b)))
                if split == "check" and threshold == 0.25:
                    for key in sorted(common):
                        name, idx = key
                        details.append(dict(image_id=name, object_id=idx,
                                            category=meta["classes"][boxes[name][idx-1][0]],
                                            variant=variant, missed_11n=int(key in loss_a),
                                            missed_26n=int(key in loss_b)))
    write(out / "common_objects.csv", summary)
    write(out / "common_check.csv", details)
    write(out / "source_balance.csv", balance)


def choices(run, out):
    rows = read(run / "report/measurements.csv")
    scores = {(r["split"], r["model"], r["variant"]): float(r["mAP50_pct"]) for r in rows}
    sizes = {(r["split"], r["variant"]): int(r["total_bytes"]) for r in rows}
    variants = [r["variant"] for r in rows if r["split"] == "selection"
                and r["model"] == MODELS[0] and r["variant"] != "original"]
    results = []
    for base in ("q95", "original"):
        for tolerance in (5, 2):
            for models in [(MODELS[0],), (MODELS[1],), MODELS]:
                valid = [v for v in variants if all(
                    scores["selection", model, base] - scores["selection", model, v]
                    <= tolerance + 1e-10 for model in models)]
                # All candidate file sizes differ on this dataset.
                if len({sizes["selection", v] for v in valid}) != len(valid):
                    raise ValueError("Tied candidate sizes")
                chosen = min(valid, key=lambda v: sizes["selection", v])
                for model in models:
                    results.append(dict(
                        reference=base, tolerance_pp=tolerance, model=model,
                        policy="shared" if len(models) == 2 else "individual", variant=chosen,
                        selection_drop_pp=scores["selection", model, base] - scores["selection", model, chosen],
                        check_drop_pp=scores["check", model, base] - scores["check", model, chosen],
                        check_bytes=sizes["check", chosen],
                        saved_vs_original_pct=100 * (1 - sizes["check", chosen] / sizes["check", "original"])))
    write(out / "reference_modes.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    compare(args.run, args.out)
    choices(args.run, args.out)
