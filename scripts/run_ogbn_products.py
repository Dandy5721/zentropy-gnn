"""Run the ogbn-products grid of the paper and append one row per run to a CSV.

Grid: GCN, ResGCN and SAGE at L in {2, 3} (neighbor-sampled) and APPNP and SGC at L in {2, 4, 8, 16}
(full-graph), 10 seeds, cross-entropy and zentropy: 280 runs. Finished runs (status "ok") are skipped,
so the script can be stopped and restarted at any time. To use several GPUs, start one copy per GPU
with --shard i/n; each shard writes its own CSV next to --out.

    python scripts/run_ogbn_products.py --device cuda:0                          # everything
    python scripts/run_ogbn_products.py --backbones appnp,sgc --depths 2,4 --device cuda:0
    python scripts/run_ogbn_products.py --device cuda:1 --shard 1/4              # GPU 1 of 4
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zgnn.config import SEEDS
from zgnn.products import BACKBONES, DEPTHS, ProductsConfig, train

FIELDS = ["dataset", "backbone", "depth", "seed", "objective", "status", "val_accuracy", "test_accuracy", "best_epoch",
          "epochs_run", "seconds", "error"]


def key(row):
    return row["backbone"], int(row["depth"]), int(row["seed"]), row["objective"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbones", default=",".join(BACKBONES))
    p.add_argument("--depths", default="", help="subset of each backbone's depths (default: all of them)")
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--objectives", default="ce,z")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-root", default="data/ogb")
    p.add_argument("--workers", type=int, default=None,
                   help="sampling processes for GCN/ResGCN/SAGE (default: 6 for ce, 0 for z, as in the paper)")
    p.add_argument("--out", default="results/ogbn_products.csv")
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
    depths = {int(d) for d in split(a.depths)}
    jobs = [(bb, d, int(s), obj) for bb in split(a.backbones) for d in DEPTHS[bb] if not depths or d in depths
            for s in split(a.seeds) for obj in split(a.objectives)]
    jobs = [j for i, j in enumerate(jobs) if i % n_shards == shard and j not in done]
    print(f"{len(jobs)} runs to do -> {out}", flush=True)

    for bb, depth, seed, obj in jobs:
        cfg = ProductsConfig(backbone=bb, objective=obj, depth=depth, seed=seed, device=a.device,
                             data_root=a.data_root, workers=a.workers)
        row = dict(dataset="ogbn-products", backbone=bb, depth=depth, seed=seed, objective=obj)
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
        print(f"{bb} L={depth} seed={seed} {obj}: {row['status']} "
              f"test={row.get('test_accuracy', '')} ({row['seconds']}s)", flush=True)
        if "cuda" in a.device:
            import torch
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
