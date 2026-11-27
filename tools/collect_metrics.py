"""Collect the metrics.json files of finished runs into one table (printed as markdown and written as CSV).

    python tools/collect_metrics.py [experiments] [--csv experiments/results.csv]
"""
import argparse
import csv
import json
from pathlib import Path

COLS = ["run", "data_file", "seq_len", "pred_len", "best_val_epoch", "test_mse", "test_mae", "params",
        "flops_per_sample_M"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="experiments")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rows = []
    for p in sorted(Path(a.root).rglob("metrics.json")):
        m = json.loads(p.read_text())
        rows.append({"run": str(p.parent.relative_to(a.root)), **{k: m.get(k) for k in COLS[1:]}})
    if not rows:
        print(f"no metrics.json under {a.root}")
        return
    print("| " + " | ".join(COLS) + " |\n|" + "---|" * len(COLS))
    for r in rows:
        print("| " + " | ".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in COLS) + " |")
    out = a.csv or str(Path(a.root) / "results.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
