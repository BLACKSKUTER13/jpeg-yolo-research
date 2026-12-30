"""Recompute the paper from the reviewed boxes and archived predictions."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(name, *args):
    subprocess.run([sys.executable, ROOT / "research" / (name + ".py"), *args],
                   cwd=ROOT, check=True)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "recomputed").resolve()
    if out.exists():
        raise SystemExit(f"Select a new output directory. Already exists: {out}")
    run("score", "measurements", "dataset/review.json", out)
    run("tradeoff", out, out / "report", "--holdout")
    for group in ("all", "selection", "check", "check49", "without46"):
        run("diagnostics", out, out / group, "--split", group)
    run("stability", out, "dataset/splits.csv", out / "report/stability.csv")
    run("class_limits", out / "report")
    run("compare_source", out, out / "report")
    run("plot_ap", out, out)
    # Different platforms may encode plots differently. Check numeric tables.
    inputs = ROOT / "measurements"
    tables = [p for p in inputs.rglob("*.csv") if p.parent.name != "detections"
              and p.name != "sizes.csv"]
    changed = [str(p.relative_to(inputs)) for p in tables
               if p.read_text(encoding="utf-8-sig") !=
               (out / p.relative_to(inputs)).read_text(encoding="utf-8-sig")]
    if changed:
        raise SystemExit("Check differences in numeric tables: " + ", ".join(changed))
    print(f"Matched {len(tables)} numeric tables. Output: {out}")


if __name__ == "__main__":
    main()
