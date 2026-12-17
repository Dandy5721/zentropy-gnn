"""Shared job loop of the experiment scripts: one CSV row per run, finished runs skipped on restart, ``--shard i/n``
to split a grid over several processes (each shard writes its own CSV)."""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path


def shard_path(out: str, shard: str) -> Path:
    index, count = map(int, shard.split("/"))
    path = Path(out)
    if count > 1:
        path = path.with_name(f"{path.stem}.shard{index}{path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def run_jobs(jobs, run, out, shard, key_fields, fields, device="cpu"):
    """``jobs``: list of dicts. ``run(job)`` returns a result dataclass or dict. A job is skipped when a row with the
    same ``key_fields`` and status "ok" is already in the CSV."""
    index, count = map(int, shard.split("/"))
    if not 0 <= index < count:
        raise SystemExit("--shard i/n needs 0 <= i < n")
    path = shard_path(out, shard)
    key = lambda row: tuple(str(row.get(k, "")) for k in key_fields)
    done, columns = set(), fields
    if path.exists():
        with path.open(newline="") as fh:
            reader = csv.DictReader(fh)
            done = {key(r) for r in reader if r.get("status") == "ok"}
            columns = reader.fieldnames or fields
    todo = [j for i, j in enumerate(jobs) if i % count == index and key(j) not in done]
    print(f"{len(todo)} runs to do -> {path}", flush=True)
    for job in todo:
        row = dict(job)
        t0 = time.perf_counter()
        try:
            result = run(job)
            row |= (asdict(result) if is_dataclass(result) else dict(result)) | dict(status="ok", error="")
        except Exception as error:  # e.g. out of memory; recorded, and retried on the next invocation
            row |= dict(status="failed", error=repr(error)[:300])
        row["seconds"] = f"{time.perf_counter() - t0:.1f}"
        new = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(" ".join(f"{k}={job[k]}" for k in key_fields) + f": {row['status']} ({row['seconds']}s)", flush=True)
        if "cuda" in device:
            import torch
            torch.cuda.empty_cache()
