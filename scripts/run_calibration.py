"""Calibration of cross-entropy and zentropy on the test nodes (main-table protocol, L=2).

For every run: test accuracy, negative log-likelihood, Brier score and expected calibration error (15 equal-width
confidence bins), before and after one global temperature fitted on the validation negative log-likelihood.

    python scripts/run_calibration.py --device cuda:0
    python scripts/run_calibration.py --report results/calibration/runs*.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zgnn.objective import zentropy_logits
from zgnn.runs import run_jobs
from zgnn.stats import sign_flip_p
from zgnn.train import TrainConfig, resolve, train

DATASETS = ("squirrel", "chameleon", "Cornell", "Texas", "Wisconsin", "squirrel-filtered", "chameleon-filtered",
            "roman-empire", "amazon-ratings")
BINS = 15
METRICS = ("acc", "nll", "brier", "ece")
FIELDS = (["dataset", "backbone", "depth", "seed", "objective", "status"] + list(METRICS)
          + [f"ts_{m}" for m in METRICS] + ["ts_temperature", "seconds", "error"])
KEY = ["dataset", "backbone", "depth", "seed", "objective"]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(scores, y):
    p = softmax(scores)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean())


def fit_temperature(scores, y):
    """Global temperature minimizing the validation NLL: a log-spaced grid, then a local refinement."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 200))
    t = grid[int(np.argmin([nll(scores / c, y) for c in grid]))]
    for step in (0.5, 0.25, 0.1, 0.05, 0.02, 0.01):
        for cand in (t * (1 - step), t * (1 + step)):
            if nll(scores / cand, y) < nll(scores / t, y):
                t = cand
    return float(t)


def metrics(scores, y):
    p = softmax(scores)
    conf, pred = p.max(1), p.argmax(1)
    correct = (pred == y).astype(float)
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1
    edges = np.linspace(0, 1, BINS + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return dict(acc=100 * correct.mean(), nll=nll(scores, y), brier=float(((p - onehot) ** 2).sum(1).mean()),
                ece=100 * ece)


def calibration_run(cfg: TrainConfig):
    result, model, data = train(cfg, return_model=True)
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        if cfg.objective == "z":
            energy, entropy, _, _, temperature = out
            out = zentropy_logits(energy, entropy, temperature, resolve(cfg).gamma)
    scores = out.cpu().numpy()
    y = data.y.cpu().numpy()
    val, test = data.val_mask.cpu().numpy(), data.test_mask.cpu().numpy()
    row = metrics(scores[test], y[test])
    t = fit_temperature(scores[val], y[val])
    row |= {f"ts_{k}": v for k, v in metrics(scores[test] / t, y[test]).items()} | dict(ts_temperature=t)
    return row


def report(paths):
    runs = defaultdict(dict)                       # (dataset, backbone, objective) -> seed -> row
    for path in paths:
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["status"] == "ok":
                    runs[(r["dataset"], r["backbone"], r["objective"])][int(r["seed"])] = r
    print(f"{'dataset':19} {'backbone':8} {'ECE ce':>7} {'ECE z':>6} {'dECE':>6} {'p':>6} | "
          f"{'ECE ce+TS':>9} {'ECE z+TS':>8} {'dNLL+TS':>8} {'p':>6}")
    for ds, bb in sorted({k[:2] for k in runs}):
        ce, z = runs.get((ds, bb, "ce"), {}), runs.get((ds, bb, "z"), {})
        seeds = sorted(set(ce) & set(z))
        if len(seeds) < 2:
            continue
        get = lambda rows, k: np.array([float(rows[s][k]) for s in seeds])
        d_ece, d_nll = get(z, "ece") - get(ce, "ece"), get(z, "ts_nll") - get(ce, "ts_nll")
        print(f"{ds:19} {bb:8} {get(ce, 'ece').mean():7.1f} {get(z, 'ece').mean():6.1f} {d_ece.mean():+6.1f} "
              f"{sign_flip_p(d_ece):6.3f} | {get(ce, 'ts_ece').mean():9.1f} {get(z, 'ts_ece').mean():8.1f} "
              f"{d_nll.mean():+8.3f} {sign_flip_p(d_nll):6.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--backbones", default="gcn,gatv2,gcnii,appnp")
    p.add_argument("--seeds", default=",".join(map(str, range(10))))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="results/calibration/runs.csv")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--report", nargs="*", help="only print the summary of these CSVs")
    a = p.parse_args()
    if a.report:
        return report(a.report)
    split = lambda s: [x for x in s.split(",") if x]
    jobs = [dict(dataset=ds, backbone=bb, depth=2, seed=int(s), objective=obj)
            for ds, bb, s, obj in itertools.product(split(a.datasets), split(a.backbones), split(a.seeds), ("ce", "z"))]
    run = lambda job: calibration_run(TrainConfig(dataset=job["dataset"], backbone=job["backbone"], depth=2,
                                                  seed=job["seed"], objective=job["objective"], device=a.device,
                                                  data_root=a.data_root))
    run_jobs(jobs, run, a.out, a.shard, KEY, FIELDS, a.device)


if __name__ == "__main__":
    main()
