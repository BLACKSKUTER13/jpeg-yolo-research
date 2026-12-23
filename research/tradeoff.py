"""Summarise an existing JPEG experiment without modifying the run."""
import argparse
import csv
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ("yolo11n", "yolo26n")
LEVELS = {"original": None, **{f"q{q:02}":q for q in (95,75,50,30,15,5)}}
CLASSES = ("book","cell phone","cup")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarise(run, split, ids):
    sizes = [r for r in read(run/"sizes.csv") if r["image_id"] in ids]
    require(len(sizes)==len(ids)*len(LEVELS) and
            {(r["image_id"],r["variant"]) for r in sizes} ==
            {(i,v) for i in ids for v in LEVELS}, "Incomplete or repeated JPEG series")
    for i in ids:
        same = {(r["source_sha256"],r["width"],r["height"]) for r in sizes if r["image_id"]==i}
        require(len(same)==1, "Changed geometry or original: "+i)
    totals = {}
    for r in sizes:
        v = r["variant"]
        require((int(r["jpeg_quality"]) if r["jpeg_quality"] else None)==LEVELS[v]
                and int(r["file_bytes"])>0, "Invalid JPEG level or size")
        totals[v] = totals.get(v,0)+int(r["file_bytes"])
    records = [r for r in read(run/"metrics"/"ap.csv") if r["split"]==split]
    ap = {(r["model"],r["variant"],r["class"]):r for r in records}
    expected = {(m,v,c) for m in MODELS for v in LEVELS for c in ("all",*CLASSES)}
    require(set(ap)==expected and len(ap)==len(records), "Incomplete or duplicated metrics")
    counts = {c:int(ap[MODELS[0],"original",c]["gt_count"]) for c in CLASSES}
    require(min(counts.values())>0, f"{split}: not all classes represented {counts}")
    counts["all"] = sum(counts.values())
    for (m,v,c),r in ap.items():
        require(int(r["n_originals"])==len(ids) and int(r["gt_count"])==counts[c]
                and (int(r["jpeg_quality"]) if r["jpeg_quality"] else None)==LEVELS[v],
                "Mismatched metrics")
        for field in ("ap50","ap50_95"):
            require(0<=float(r[field])<=1, "Invalid AP")
            if c=="all":
                avg = sum(float(ap[m,v,k][field]) for k in CLASSES)/len(CLASSES)
                require(math.isclose(float(r[field]),avg,abs_tol=1e-8), "Check class averaging")
    rows = []
    for m in MODELS:
        base = float(ap[m,"q95","all"]["ap50"])
        for v,q in LEVELS.items():
            r = ap[m,v,"all"]
            rows.append(dict(split=split, n=len(ids), model=m, variant=v, Q=q,
                             total_bytes=totals[v], mean_KiB=totals[v]/len(ids)/1024,
                             saving_vs_q95_pct=100*(1-totals[v]/totals["q95"]) if q else None,
                             saving_vs_source_pct=100*(1-totals[v]/totals["original"]),
                             mAP50_pct=100*float(r["ap50"]), mAP50_95_pct=100*float(r["ap50_95"]),
                             drop_vs_q95_pp=100*(base-float(r["ap50"])) if q else None,
                             **{f"n_{c}":counts[c] for c in CLASSES},
                             **{f"AP50_pct_{c}":100*float(ap[m,v,c]["ap50"]) for c in CLASSES}))
    return rows


def choose(rows, tolerance):
    eligible = [r for r in rows if r["Q"] and r["drop_vs_q95_pp"]<=tolerance+1e-10]
    return min(eligible,key=lambda r:(r["total_bytes"],-r["mAP50_pct"],-r["Q"]))


def figure(rows, out):
    fig,ax = plt.subplots(figsize=(4.5,3.3),layout="constrained")
    for m,color,marker in zip(MODELS,["#11647D","#AA451E"],["o","s"]):
        pts = sorted((r for r in rows if r["model"]==m and r["Q"]),key=lambda r:r["mean_KiB"])
        ax.plot([r["mean_KiB"] for r in pts],[r["mAP50_pct"] for r in pts],
                marker=marker,color=color,label=m.replace("yolo","YOLO"),lw=1.6,ms=5)
    ax.set(xlabel="Средний размер файла, КиБ",ylabel="mAP50, %",ylim=(-2,103))
    ax.grid(alpha=.22)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2,frameon=False)
    fig.savefig(out/"tradeoff.png",dpi=320)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("out",type=Path,help="New output directory")
    parser.add_argument("--holdout",action="store_true",help="Select on selection and evaluate on check")
    args = parser.parse_args()
    meta = json.loads((args.run/"run.json").read_text(encoding="utf-8"))
    require(not meta["inference_only"] and meta["variants"]==LEVELS and
            tuple(meta["classes"])==CLASSES,"Expected a labelled three-class experiment")
    groups = meta["split_image_ids"]
    require(len(set(groups["all"]))==len(groups["all"])==meta["original_count"],"Invalid manifest")
    if args.holdout:
        require({"selection","check"}<=groups.keys(),"Run with --splits first")
        a,b = (set(groups[s]) for s in ("selection","check"))
        require(a and b and not a&b and a|b==set(groups["all"]),"Invalid split")
    splits = ("selection","check") if args.holdout else ("all",)
    data = {s:summarise(args.run,s,groups[s]) for s in splits}
    results = []
    for m in MODELS:
        for tol in (5,2):
            picked = choose([r for r in data[splits[0]] if r["model"]==m],tol)
            for s in splits:
                row = next(r for r in data[s] if r["model"]==m and r["Q"]==picked["Q"])
                results.append(dict(tolerance_pp=tol,within_limit=row["drop_vs_q95_pp"]<=tol+1e-10,**row))
                print(m,tol,s,"Q",row["Q"],"within limit",results[-1]["within_limit"])
    args.out.mkdir(parents=True,exist_ok=False)
    write(args.out/"measurements.csv",[r for s in splits for r in data[s]])
    write(args.out/"choices.csv",results)
    figure(data[splits[-1]],args.out)


if __name__=="__main__":
    main()
