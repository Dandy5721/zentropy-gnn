"""Summarize runs into table cells.

For every (dataset, backbone, depth) with ten paired runs (seeds for node classification, folds for graph
classification), reports the test metric of two arms (mean and std, in %), their mean paired difference (first arm
minus second), how many runs the first arm wins, and the two-sided paired sign-flip p-value. Writes a CSV and prints
the per-dataset significance counts. Works on the CSVs of the run_*.py scripts (run_calibration.py has its own
--report).

    python scripts/summarize.py results/node_classification*.csv --out results/summary/node_classification.csv
    python scripts/summarize.py results/platonov/benchmarks*.csv --pair lin_s,ce --out results/summary/lin_s.csv
    python scripts/summarize.py results/platonov/labels*.csv --pair z,ce --by label_fraction \
        --out results/summary/platonov_labels.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zgnn.stats import paired_summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+")
    p.add_argument("--pair", default="z,ce", help="two values of the 'objective' column: first,second")
    p.add_argument("--by", default="", help="further columns that define a cell, e.g. label_fraction,imbalance")
    p.add_argument("--out", default="results/summary/summary.csv")
    p.add_argument("--alpha", type=float, default=0.05)
    a = p.parse_args()
    first, second = a.pair.split(",")
    extra = [c for c in a.by.split(",") if c]

    acc = defaultdict(lambda: defaultdict(dict))
    precision = {}
    for path in a.csv:
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh)
            if "status" not in (reader.fieldnames or []):
                print(f"skipping {path}: not a run CSV")
                continue
            for r in reader:
                if r["status"] != "ok":
                    continue
                backbone = r.get("backbone") or r.get("model")
                metric = r.get("test_accuracy") or r.get("test_metric")
                cell = ((r["dataset"], backbone, r.get("depth", ""), r.get("optimizer", ""))
                        + tuple(r.get(c, "") for c in extra))
                run = int(r["seed"] if "seed" in r else r["fold"])
                acc[cell][r["objective"]][run] = 100 * float(metric)
                precision[cell] = r.get("precision") or "float32"

    names = ["dataset", "backbone", "depth", "optimizer"] + extra
    rows = []
    for cell in sorted(acc):
        s = paired_summary(acc[cell].get(second, {}), acc[cell].get(first, {}))
        if s is not None:
            rows.append(dict(zip(names, cell), precision=precision[cell], n=s["n"],
                             first_mean=s["z_mean"], first_std=s["z_std"], second_mean=s["ce_mean"],
                             second_std=s["ce_std"], delta=s["delta"], wins=s["wins"], p_value=s["p_value"]))
    fields = names + ["precision", "n", "first_mean", "first_std", "second_mean", "second_std", "delta", "wins",
                      "p_value"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} complete cells, {first} minus {second} -> {a.out}")
    print(f"{'dataset':<15} {'cells':>5} {first + ' better':>12} {second + ' better':>12} {'mean delta':>10}")
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        sub = [r for r in rows if r["dataset"] == ds]
        up = sum(r["p_value"] <= a.alpha and r["delta"] > 0 for r in sub)
        down = sum(r["p_value"] <= a.alpha and r["delta"] < 0 for r in sub)
        mean = sum(r["delta"] for r in sub) / len(sub)
        print(f"{ds:<15} {len(sub):>5} {up:>12} {down:>12} {mean:>+10.2f}")


if __name__ == "__main__":
    main()
