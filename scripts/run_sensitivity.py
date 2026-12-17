"""Sensitivity of Z-GNN to its own settings, and loss-level alternatives to cross-entropy, on ten settings
(main-table protocol, ten seeds).

Zentropy arms (each against the default "z"): the three auxiliary penalties switched off one at a time and together,
gamma in {0, 0.001, 0.1}, the temperature range [0.5, 2] and [0.1, 5], and 2, 3 or 12 temperature anchors.
Cross-entropy arms: plain cross-entropy, label smoothing 0.1, logit adjustment, focal loss.

    python scripts/run_sensitivity.py --device cuda:0
    python scripts/summarize.py results/sensitivity/runs*.csv --pair aux_none,z --out results/summary/aux_none.csv
    python scripts/summarize.py results/sensitivity/runs*.csv --pair z,ce_focal --out results/summary/focal.csv
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zgnn.runs import run_jobs
from zgnn.train import TrainConfig, train

SETTINGS = [("squirrel", "gcnii", 2), ("squirrel", "gatv2", 2), ("squirrel", "appnp", 2), ("chameleon", "gcnii", 2),
            ("Cornell", "gatv2", 16), ("Citeseer", "gatv2", 4), ("Citeseer", "appnp", 32), ("Pubmed", "gcn", 8),
            ("roman-empire", "gatv2", 2), ("amazon-ratings", "sage", 2)]
# Citeseer/APPNP at L=32 runs in float64 for every arm and seed, the precision used for this setting in the SI.
FLOAT64 = {("Citeseer", "appnp", 32)}
Z_ARMS = {
    "z": {},
    "aux_mu0": dict(mu=0.0),
    "aux_mi0": dict(temperature_mi_weight=0.0),
    "aux_e0": dict(energy_reg_weight=0.0),
    "aux_none": dict(mu=0.0, temperature_mi_weight=0.0, energy_reg_weight=0.0),
    "gamma0": dict(gamma=0.0),
    "gamma0.001": dict(gamma=0.001),
    "gamma0.1": dict(gamma=0.1),
    "trange0.5-2.0": dict(temp_min=0.5, temp_max=2.0),
    "trange0.1-5.0": dict(temp_min=0.1, temp_max=5.0),
    "anchors2": dict(num_temps=2),
    "anchors3": dict(num_temps=3),
    "anchors12": dict(num_temps=12),
}
CE_ARMS = {"ce": "ce", "ce_ls": "label_smoothing", "ce_la": "logit_adjustment", "ce_focal": "focal"}
FIELDS = ["dataset", "backbone", "depth", "seed", "objective", "precision", "status", "val_accuracy", "test_accuracy",
          "val_loss", "best_epoch", "epochs_run", "seconds", "error"]
KEY = ["dataset", "backbone", "depth", "seed", "objective"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", default=",".join(list(Z_ARMS) + list(CE_ARMS)))
    p.add_argument("--seeds", default=",".join(map(str, range(10))))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="results/sensitivity/runs.csv")
    p.add_argument("--shard", default="0/1")
    a = p.parse_args()
    split = lambda s: [x for x in s.split(",") if x]
    jobs = [dict(dataset=ds, backbone=bb, depth=L, seed=int(s), objective=arm)
            for (ds, bb, L), arm, s in itertools.product(SETTINGS, split(a.arms), split(a.seeds))]

    def run(job):
        arm, cell = job["objective"], (job["dataset"], job["backbone"], job["depth"])
        if arm in Z_ARMS:
            options = dict(objective="z", **Z_ARMS[arm])
        else:
            options = dict(objective="ce", ce_loss=CE_ARMS[arm])
        cfg = TrainConfig(dataset=cell[0], backbone=cell[1], depth=cell[2], seed=job["seed"], device=a.device,
                          data_root=a.data_root, precision="float64" if cell in FLOAT64 else "auto", **options)
        return train(cfg)

    run_jobs(jobs, run, a.out, a.shard, KEY, FIELDS, a.device)


if __name__ == "__main__":
    main()
