"""Choose the coefficient pair (lambda_sub, lambda_anchor) of a backbone on validation, as for every backbone of the
paper: zentropy is trained with every pair of a grid on the eight node-classification graphs, and the pair with the
best validation accuracy pooled over graphs and seeds is selected. Test accuracy is not used.

    python scripts/calibrate_coefficients.py --backbones gin,graphconv,mixhop,transformer --device cuda:0
    python scripts/calibrate_coefficients.py --select results/coefficients/grid*.csv
zgnn/config.py lists the pairs used in the paper: LAMBDAS for the seven main backbones (--grid full --depths 2,16)
and LAMBDAS_EXTRA for the four further encoders (the default grid at L=2).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zgnn.config import DATASET_DEFAULTS
from zgnn.runs import run_jobs
from zgnn.train import TrainConfig, train

GRIDS = {
    "small": tuple(itertools.product((0.25, 1.0, 4.0), (0.25, 1.0))),                         # further encoders
    "full": tuple(itertools.product((0.1, 0.25, 0.5, 1.0, 2.0, 4.0), (0.1, 0.25, 0.5, 1.0))),  # main backbones
}
FIELDS = ["dataset", "backbone", "depth", "seed", "bucket_weight", "distill_weight", "status", "val_accuracy",
          "test_accuracy", "seconds", "error"]
KEY = ["dataset", "backbone", "depth", "seed", "bucket_weight", "distill_weight"]


def select(paths):
    """Best pooled validation accuracy per backbone, after excluding every pair under which a run diverged
    (non-finite training loss)."""
    val, diverged = defaultdict(list), set()
    for path in paths:
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                pair = (r["backbone"], float(r["bucket_weight"]), float(r["distill_weight"]))
                if r["status"] == "ok":
                    val[pair].append(float(r["val_accuracy"]))
                elif "non-finite" in r.get("error", ""):
                    diverged.add(pair)
    for pair in sorted(diverged):
        print(f"{pair[0]}: lambda_sub={pair[1]:g}, lambda_anchor={pair[2]:g} excluded (a run diverged)")
    for bb in sorted({k[0] for k in val}):
        ranked = sorted(((sum(v) / len(v), k[1], k[2], len(v)) for k, v in val.items()
                         if k[0] == bb and k not in diverged), reverse=True)
        best = ranked[0]
        line = (f"{bb}: lambda_sub={best[1]:g}, lambda_anchor={best[2]:g} "
                f"(pooled validation accuracy {100 * best[0]:.2f}, {best[3]} runs)")
        if len(ranked) > 1:
            line += f", next best {100 * ranked[1][0]:.2f}"
        print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbones", default="gin,graphconv,mixhop,transformer")
    p.add_argument("--grid", choices=tuple(GRIDS), default="small")
    p.add_argument("--depths", default="2")
    p.add_argument("--seeds", default=",".join(map(str, range(10))))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="results/coefficients/grid.csv")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--select", nargs="*", help="only report the selected pair from these CSVs")
    a = p.parse_args()
    if a.select:
        return select(a.select)
    split = lambda s: [x for x in s.split(",") if x]
    jobs = [dict(dataset=ds, backbone=bb, depth=int(d), seed=int(s), bucket_weight=ls, distill_weight=la)
            for bb, (ls, la), d, ds, s in itertools.product(split(a.backbones), GRIDS[a.grid], split(a.depths),
                                                             DATASET_DEFAULTS, split(a.seeds))]

    def run(job):
        return train(TrainConfig(dataset=job["dataset"], backbone=job["backbone"], depth=job["depth"], seed=job["seed"],
                                 objective="z", bucket_weight=job["bucket_weight"], distill_weight=job["distill_weight"],
                                 device=a.device, data_root=a.data_root))

    run_jobs(jobs, run, a.out, a.shard, KEY, FIELDS, a.device)


if __name__ == "__main__":
    main()
