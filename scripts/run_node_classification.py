"""Run the node-classification grid of the paper and append one row per run to a CSV.

Grid: 8 graphs x 7 backbones x 7 depths x 10 seeds x {cross-entropy, zentropy} = 7,840 runs. Finished runs
(status "ok") are skipped, so the script can be stopped and restarted at any time. To use several GPUs,
start one copy per GPU with --shard i/n; each shard writes its own CSV next to --out.

    python scripts/run_node_classification.py --device cuda:0                       # everything
    python scripts/run_node_classification.py --datasets Cora,Citeseer --depths 2,4,8 --device cuda:0
    python scripts/run_node_classification.py --device cuda:1 --shard 1/4           # GPU 1 of 4
    python scripts/run_node_classification.py --optimizer adamw --out results/adamw/node_classification.csv
    python scripts/summarize.py results/node_classification*.csv --out results/summary/node_classification.csv

The deepest GATv2 cells on Pubmed and squirrel need more than 24 GB of GPU memory; set ZGNN_GRAD_CHECKPOINT=1 to
run them with less.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zgnn.backbones import BACKBONES
from zgnn.config import DATASET_DEFAULTS, DEPTHS, SEEDS
from zgnn.train import TrainConfig, train

FIELDS = ["dataset", "backbone", "depth", "seed", "objective", "optimizer", "precision", "status", "val_accuracy",
          "test_accuracy", "val_loss", "best_epoch", "epochs_run", "mean_temperature", "std_temperature",
          "seconds", "error"]


def key(row):
    return row["dataset"], row["backbone"], int(row["depth"]), int(row["seed"]), row["objective"], row["optimizer"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default=",".join(DATASET_DEFAULTS))
    p.add_argument("--backbones", default=",".join(BACKBONES))
    p.add_argument("--depths", default=",".join(map(str, DEPTHS)))
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--objectives", default="ce,z")
    p.add_argument("--optimizer", choices=("adam", "adamw"), default="adam")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="results/node_classification.csv")
    p.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    a = p.parse_args()

    shard, n_shards = map(int, a.shard.split("/"))
    if not 0 <= shard < n_shards:
        raise SystemExit("--shard i/n needs 0 <= i < n")
    out = Path(a.out)
    if n_shards > 1:
        out = out.with_name(f"{out.stem}.shard{shard}{out.suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open(newline="") as fh:
            done = {key(r) for r in csv.DictReader(fh) if r["status"] == "ok"}

    split = lambda s: [x for x in s.split(",") if x]
    jobs = [(ds, bb, int(d), int(s), obj, a.optimizer) for d, ds, bb, s, obj in itertools.product(
        split(a.depths), split(a.datasets), split(a.backbones), split(a.seeds), split(a.objectives))]
    jobs = [j for i, j in enumerate(jobs) if i % n_shards == shard and j not in done]
    print(f"{len(jobs)} runs to do -> {out}", flush=True)

    for ds, bb, depth, seed, obj, opt in jobs:
        cfg = TrainConfig(dataset=ds, backbone=bb, objective=obj, depth=depth, seed=seed, device=a.device,
                          data_root=a.data_root, optimizer=opt)
        row = dict(dataset=ds, backbone=bb, depth=depth, seed=seed, objective=obj, optimizer=opt)
        t0 = time.perf_counter()
        try:
            row |= asdict(train(cfg)) | dict(status="ok", error="")
        except Exception as error:  # e.g. out of memory; recorded and retried on the next invocation
            row |= dict(status="failed", error=repr(error)[:300])
        row["seconds"] = f"{time.perf_counter() - t0:.1f}"
        new = not out.exists() or out.stat().st_size == 0
        with out.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"{ds} {bb} L={depth} seed={seed} {obj}: {row['status']} "
              f"test={row.get('test_accuracy', '')} ({row['seconds']}s)", flush=True)
        if "cuda" in a.device:
            import torch
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
