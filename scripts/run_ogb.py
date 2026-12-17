"""Run the ogbn-arxiv / ogbn-mag grid (full batch) and append one row per run to a CSV.

Grid: 7 backbones on arxiv (6 on mag, no GATv2) x L in {2,4,8,16} x 10 seeds x {ce, z}. Finished rows are
skipped; --shard i/n splits the grid across GPUs. Requires the `ogb` package; data goes to --data-root.

    python scripts/run_ogb.py --dataset arxiv --device cuda:0
    python scripts/run_ogb.py --dataset mag --device cuda:1 --shard 1/2
    python scripts/summarize.py results/ogbn_arxiv*.csv --out results/summary/ogbn_arxiv.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zgnn.backbones import BACKBONES
from zgnn.config import SEEDS
from zgnn.ogb import OGB_DATASETS, OGBConfig, train_ogb

FIELDS = ["dataset", "backbone", "depth", "seed", "objective", "status", "hidden_dim", "distill_weight",
          "bucket_weight", "val_accuracy", "test_accuracy", "best_epoch", "epochs_run", "seconds", "error"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=OGB_DATASETS, required=True)
    p.add_argument("--backbones", default=None, help="default: all seven on arxiv, all but gatv2 on mag")
    p.add_argument("--depths", default="2,4,8,16")
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--objectives", default="ce,z")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-root", default="data/ogb")
    p.add_argument("--out", default=None, help="default: results/ogbn_<dataset>.csv")
    p.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    a = p.parse_args()

    backbones = a.backbones or ",".join(b for b in BACKBONES if a.dataset == "arxiv" or b != "gatv2")
    shard, n_shards = map(int, a.shard.split("/"))
    if not 0 <= shard < n_shards:
        raise SystemExit("--shard i/n needs 0 <= i < n")
    out = Path(a.out or f"results/ogbn_{a.dataset}.csv")
    if n_shards > 1:
        out = out.with_name(f"{out.stem}.shard{shard}{out.suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open(newline="") as fh:
            done = {(r["backbone"], int(r["depth"]), int(r["seed"]), r["objective"])
                    for r in csv.DictReader(fh) if r["status"] == "ok" and r["dataset"] == a.dataset}

    split = lambda s: [x for x in s.split(",") if x]
    jobs = list(itertools.product(split(backbones), map(int, split(a.depths)), map(int, split(a.seeds)),
                                  split(a.objectives)))
    jobs = [j for i, j in enumerate(jobs) if i % n_shards == shard and j not in done]
    print(f"{len(jobs)} runs to do -> {out}", flush=True)

    for bb, depth, seed, obj in jobs:
        row = dict(dataset=a.dataset, backbone=bb, depth=depth, seed=seed, objective=obj)
        t0 = time.perf_counter()
        try:
            row |= train_ogb(OGBConfig(dataset=a.dataset, backbone=bb, objective=obj, depth=depth, seed=seed,
                                       device=a.device, data_root=a.data_root)) | dict(status="ok", error="")
        except Exception as error:
            row |= dict(status="failed", error=repr(error)[:300])
        row["seconds"] = f"{time.perf_counter() - t0:.1f}"
        new = not out.exists() or out.stat().st_size == 0
        with out.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"{a.dataset} {bb} L={depth} seed={seed} {obj}: {row['status']} test={row.get('test_accuracy', '')} "
              f"({row['seconds']}s)", flush=True)
        if "cuda" in a.device:
            import torch
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
