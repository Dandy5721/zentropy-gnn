"""Cross-entropy and zentropy under the baseline protocol of Platonov et al. (2023) (zgnn/platonov.py).

    # benchmarks of Platonov et al. (coefficients calibrated on validation)
    python scripts/run_platonov.py --device cuda:0                    # -> results/platonov/benchmarks.csv
    # the same with the coefficients inherited from the main-table backbones, and the lin_s control
    python scripts/run_platonov.py --pairs inherited --objectives ce,z,lin_s --out results/platonov/inherited.csv
    # calibration grid of the coefficient pair (validation metric pooled over the five benchmarks)
    python scripts/run_platonov.py --objectives z --grid --out results/platonov/grid.csv
    # large non-homophilous graphs of Lim et al. (2021)
    python scripts/run_platonov.py --datasets penn94,arxiv-year,genius --models GCN,SAGE,GAT-sep,GT-sep \\
        --pairs inherited --out results/platonov/large.csv
    # label scarcity, label noise, long-tailed labels (with and without logit adjustment)
    python scripts/run_platonov.py --datasets roman-empire,amazon-ratings,minesweeper,questions \\
        --models GCN,SAGE,GAT-sep --objectives ce,z,lin_s --label-fractions 0.02,0.05,0.1,0.2,0.5 \\
        --out results/platonov/labels.csv
    python scripts/run_platonov.py --datasets roman-empire,amazon-ratings,minesweeper,questions \\
        --models GCN,SAGE,GAT-sep --objectives ce,z,lin_s --label-noise 0.2,0.4 --out results/platonov/noise.csv
    python scripts/run_platonov.py --datasets roman-empire,amazon-ratings --models GCN,SAGE,GAT-sep \\
        --objectives ce,z,lin_s --imbalance 10,50 --balanced --logit-adjust both --out results/platonov/imbalance.csv

A label fraction f keeps f of the training and of the validation nodes, i.e. f/2 of all nodes on these 50/25/25
splits. Summaries, e.g.
    python scripts/summarize.py results/platonov/labels*.csv --pair z,ce --by label_fraction \
        --out results/summary/platonov_labels.csv
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zgnn.platonov import MODELS, PAIRS, PlatonovConfig, train
from zgnn.runs import run_jobs

DATASETS = ("roman-empire", "amazon-ratings", "minesweeper", "tolokers", "questions")
GRID = tuple(itertools.product((0.25, 1.0, 4.0), (0.25, 1.0)))       # (lambda_sub, lambda_anchor)
FIELDS = ["dataset", "model", "objective", "seed", "lam_sub", "lam_anchor", "label_fraction", "label_noise",
          "imbalance", "logit_adjust", "status", "metric", "val_metric", "test_metric", "val_loss", "best_step",
          "steps_run", "mean_temperature", "std_temperature", "seconds", "error"]
KEY = ["dataset", "model", "objective", "seed", "lam_sub", "lam_anchor", "label_fraction", "label_noise",
       "imbalance", "logit_adjust"]


def floats(s):
    return [float(x) for x in s.split(",") if x]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--objectives", default="ce,z")
    p.add_argument("--seeds", default=",".join(map(str, range(10))))
    p.add_argument("--pairs", choices=tuple(PAIRS), default="calibrated", help="coefficient pair of each model")
    p.add_argument("--grid", action="store_true", help="every pair of the 3 x 2 calibration grid (zentropy only)")
    p.add_argument("--label-fractions", default="", help="comma-separated fractions of the labeled nodes to keep")
    p.add_argument("--label-noise", default="", help="comma-separated fractions of training labels to corrupt")
    p.add_argument("--imbalance", default="", help="comma-separated largest-to-smallest class ratios")
    p.add_argument("--balanced", action="store_true", help="select and report balanced accuracy")
    p.add_argument("--logit-adjust", choices=("no", "yes", "both"), default="no")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="results/platonov/benchmarks.csv")
    p.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    a = p.parse_args()

    split = lambda s: [x for x in s.split(",") if x]
    fractions = floats(a.label_fractions) or [None]
    noise = floats(a.label_noise) or [None]
    ratios = [int(x) for x in split(a.imbalance)] or [None]
    adjust = {"no": [False], "yes": [True], "both": [False, True]}[a.logit_adjust]
    jobs = []
    for ds, model, f, r, rho, la, seed, obj in itertools.product(split(a.datasets), split(a.models), fractions, noise,
                                                              ratios, adjust, map(int, split(a.seeds)),
                                                              split(a.objectives)):
        pairs = GRID if (a.grid and obj == "z") else [PAIRS[a.pairs][model] if obj == "z" else ("", "")]
        for ls, lan in pairs:
            jobs.append(dict(dataset=ds, model=model, objective=obj, seed=seed, lam_sub=ls, lam_anchor=lan,
                             label_fraction="" if f is None else f, label_noise="" if r is None else r,
                             imbalance="" if rho is None else rho, logit_adjust=la))

    def run(job):
        blank = lambda v: None if v == "" else v
        cfg = PlatonovConfig(dataset=job["dataset"], model=job["model"], objective=job["objective"], seed=job["seed"],
                             device=a.device, data_root=a.data_root, lam_sub=blank(job["lam_sub"]),
                             lam_anchor=blank(job["lam_anchor"]), label_fraction=blank(job["label_fraction"]),
                             label_noise=blank(job["label_noise"]), imbalance=blank(job["imbalance"]),
                             balanced=a.balanced, logit_adjust=job["logit_adjust"])
        return train(cfg)

    run_jobs(jobs, run, a.out, a.shard, KEY, FIELDS, a.device)


if __name__ == "__main__":
    main()
