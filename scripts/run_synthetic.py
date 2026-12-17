"""Degree-corrected stochastic block models with an edge-homophily dial h and a degree-label dial a
(zgnn/synthetic.py), main-table protocol.

Arms: ce, z, lin_s (cross-entropy with a linear head on [h_v, s_v]) and ce_xk (cross-entropy with its loss multiplied
by k = 1 + lambda_sub of the backbone, the loss weight of the zentropy objective).

    python scripts/run_synthetic.py --device cuda:0                          # L=2, both sweeps, 4 arms
    python scripts/run_synthetic.py --sweep alpha --depths 4,8 --arms ce,z --out results/synthetic/depth.csv
    python scripts/summarize.py results/synthetic/l2*.csv --pair z,ce --out results/summary/synthetic.csv
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zgnn.config import LAMBDAS
from zgnn.runs import run_jobs
from zgnn.synthetic import name
from zgnn.train import TrainConfig, train

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
HOMOPHILY = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)
FIELDS = ["dataset", "backbone", "depth", "seed", "objective", "status", "val_accuracy", "test_accuracy", "val_loss",
          "best_epoch", "epochs_run", "seconds", "error"]
KEY = ["dataset", "backbone", "depth", "seed", "objective"]


def graphs(sweep):
    alpha = [name(h, a) for h in (0.25, 0.7) for a in ALPHAS]
    homophily = [name(h, a) for h in HOMOPHILY for a in (0.0, 1.0) if name(h, a) not in alpha]
    return {"alpha": alpha, "homophily": homophily, "both": alpha + homophily}[sweep]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", choices=("alpha", "homophily", "both"), default="both")
    p.add_argument("--backbones", default="gcn,gatv2,gcnii")
    p.add_argument("--depths", default="2")
    p.add_argument("--seeds", default=",".join(map(str, range(10))))
    p.add_argument("--arms", default="ce,z,lin_s,ce_xk")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="results/synthetic/l2.csv")
    p.add_argument("--shard", default="0/1")
    a = p.parse_args()
    split = lambda s: [x for x in s.split(",") if x]
    jobs = [dict(dataset=g, backbone=bb, depth=int(d), seed=int(s), objective=arm)
            for d, g, bb, s, arm in itertools.product(split(a.depths), graphs(a.sweep), split(a.backbones),
                                                       split(a.seeds), split(a.arms))]

    def run(job):
        arm = job["objective"]
        extra = {}
        if arm == "ce_xk":
            extra = dict(ce_loss_scale=1.0 + LAMBDAS[job["backbone"]]["bucket_weight"])
        cfg = TrainConfig(dataset=job["dataset"], backbone=job["backbone"], depth=job["depth"], seed=job["seed"],
                          objective="ce" if arm == "ce_xk" else arm, device=a.device, data_root=a.data_root, **extra)
        return train(cfg)

    run_jobs(jobs, run, a.out, a.shard, KEY, FIELDS, a.device)


if __name__ == "__main__":
    main()
