"""Paired comparison of cross-entropy and zentropy runs over seeds."""

from __future__ import annotations

import itertools

import numpy as np


def sign_flip_p(diffs) -> float:
    """Exact two-sided paired sign-flip test over all 2^n sign patterns of the per-seed differences, reported as
    (count + 1) / (2^n + 1), which is slightly conservative (the smallest p for n = 10 is 3/1025)."""
    d = np.asarray(diffs, float)
    if d.size < 2 or not np.any(d):
        return 1.0
    if d.size > 20:
        raise ValueError("the exact test enumerates 2^n sign patterns; use at most 20 paired runs")
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=d.size)))
    extreme = np.count_nonzero(np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12)
    return float((extreme + 1) / (len(signs) + 1))


def paired_summary(ce: dict, z: dict, min_seeds: int = 10):
    """``ce`` and ``z`` map seed -> test accuracy (in %). Returns None if fewer than ``min_seeds`` pairs."""
    seeds = sorted(set(ce) & set(z))
    if len(seeds) < min_seeds:
        return None
    a = np.array([ce[s] for s in seeds])
    b = np.array([z[s] for s in seeds])
    return dict(n=len(seeds), ce_mean=a.mean(), ce_std=a.std(ddof=1), z_mean=b.mean(), z_std=b.std(ddof=1),
                delta=(b - a).mean(), wins=int((b > a).sum()), p_value=sign_flip_p(b - a))
