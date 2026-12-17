"""Run the graph-classification grid and append one row per (cell, fold) to a CSV.

Grid: MUTAG, PROTEINS, NCI1, IMDB-BINARY, IMDB-MULTI x 7 backbones x L in {2,4,8,16} x 10 folds x {ce, z}.
Finished rows (status "ok") are skipped; --shard i/n splits the grid across processes.

    python scripts/run_graph_classification.py --device cuda:0
    python scripts/run_graph_classification.py --datasets MUTAG --depths 2 --device cpu
    python scripts/summarize.py results/graph_classification*.csv --out results/summary/graph_classification.csv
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
from zgnn.graph import GRAPH_DATASETS, GraphConfig, load_graph_dataset, make_folds, train_fold

FIELDS = ["dataset", "backbone", "depth", "fold", "objective", "status", "val_accuracy", "test_accuracy",
          "best_epoch", "epochs_run", "seconds", "error"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default=",".join(GRAPH_DATASETS))
    p.add_argument("--backbones", default=",".join(BACKBONES))
    p.add_argument("--depths", default="2,4,8,16")
    p.add_argument("--folds", default=",".join(map(str, range(10))))
    p.add_argument("--objectives", default="ce,z")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-root", default="data/tud")
    p.add_argument("--out", default="results/graph_classification.csv")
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
            done = {(r["dataset"], r["backbone"], int(r["depth"]), int(r["fold"]), r["objective"])
                    for r in csv.DictReader(fh) if r["status"] == "ok"}

    split = lambda s: [x for x in s.split(",") if x]
    jobs = list(itertools.product(split(a.datasets), split(a.backbones), map(int, split(a.depths)),
                                  map(int, split(a.folds)), split(a.objectives)))
    jobs = [j for i, j in enumerate(jobs) if i % n_shards == shard and j not in done]
    print(f"{len(jobs)} runs to do -> {out}", flush=True)

    loaded = {}
    for ds, bb, depth, fold, obj in jobs:
        if ds not in loaded:
            graphs, labels, nf, nc = load_graph_dataset(ds, a.data_root, num_buckets=GraphConfig.num_buckets)
            loaded[ds] = (graphs, labels, nf, nc, make_folds(labels))
        graphs, labels, nf, nc, folds = loaded[ds]
        cfg = GraphConfig(dataset=ds, backbone=bb, objective=obj, depth=depth, fold=fold, device=a.device,
                          data_root=a.data_root)
        row = dict(dataset=ds, backbone=bb, depth=depth, fold=fold, objective=obj)
        t0 = time.perf_counter()
        try:
            row |= asdict(train_fold(cfg, graphs, labels, nf, nc, folds)) | dict(status="ok", error="")
        except Exception as error:
            row |= dict(status="failed", error=repr(error)[:300])
        row["seconds"] = f"{time.perf_counter() - t0:.1f}"
        new = not out.exists() or out.stat().st_size == 0
        with out.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"{ds} {bb} L={depth} fold={fold} {obj}: {row['status']} test={row.get('test_accuracy', '')} "
              f"({row['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
