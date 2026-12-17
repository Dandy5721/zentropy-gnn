"""Degree-corrected stochastic block models with two independent dials.

``synthg-h{h}-a{a}`` has edge homophily ``h`` and a degree-label dial ``a``: a node's expected degree is
proportional to ``b_i * exp(a * o_{y_i})``, with a base propensity ``b_i`` drawn once and fixed class offsets ``o_c``
evenly spaced in [-1, 1]. At ``a = 0`` degree carries no label information. Node count, class balance, features,
feature noise, expected edge count and the ten 10/20/70 splits are the same for every (h, a), so two graphs differ
only in the two dials. Graphs are cached under ``<root>/synthetic/`` so that every run sees identical data.
"""

from __future__ import annotations

from pathlib import Path

import torch

PREFIX = "synthg-h"


def _class_offsets(num_classes: int) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, num_classes)


def generate(alpha: float, num_nodes: int = 4000, num_classes: int = 4, avg_degree: float = 10.0,
             homophily: float = 0.7, feature_dim: int = 64, feature_noise: float = 9.0, seed: int = 12345):
    from torch_geometric.data import Data

    g = torch.Generator().manual_seed(seed)

    y = torch.arange(num_nodes) % num_classes
    y = y[torch.randperm(num_nodes, generator=g)]

    # Same base draw for every alpha; only the class-dependent stretch changes.
    base = torch.exp(torch.randn(num_nodes, generator=g) * 0.8)
    theta = base * torch.exp(alpha * _class_offsets(num_classes)[y])
    theta = theta / theta.mean()

    num_edges = int(num_nodes * avg_degree / 2)

    theta_by_class = torch.zeros(num_classes)
    theta_by_class.index_add_(0, y, theta)
    outer = theta_by_class.unsqueeze(0) * theta_by_class.unsqueeze(1)

    # Within-block and between-block mass are normalized separately to `homophily` and `1 - homophily`, so that
    # the edge homophily does not rise with alpha.
    eye = torch.eye(num_classes, dtype=torch.bool)
    block_weight = torch.zeros(num_classes, num_classes)
    block_weight[eye] = outer[eye] / outer[eye].sum() * homophily
    block_weight[~eye] = outer[~eye] / outer[~eye].sum() * (1.0 - homophily)
    block_probs = block_weight.flatten()

    pairs = torch.multinomial(block_probs, num_edges, replacement=True, generator=g)
    c_src, c_dst = pairs // num_classes, pairs % num_classes

    idx_by_class = [torch.nonzero(y == c, as_tuple=True)[0] for c in range(num_classes)]
    w_by_class = [theta[i] for i in idx_by_class]

    src = torch.empty(num_edges, dtype=torch.long)
    dst = torch.empty(num_edges, dtype=torch.long)
    for c in range(num_classes):
        for cls, out in ((c_src, src), (c_dst, dst)):
            hit = torch.nonzero(cls == c, as_tuple=True)[0]
            if hit.numel() == 0:
                continue
            picks = torch.multinomial(w_by_class[c], hit.numel(), replacement=True, generator=g)
            out[hit] = idx_by_class[c][picks]

    keep = src != dst
    src, dst = src[keep], dst[keep]
    edge_index = torch.cat((torch.stack((src, dst)), torch.stack((dst, src))), dim=1)
    edge_index = torch.unique(edge_index, dim=1)

    means = torch.randn(num_classes, feature_dim, generator=g)
    x = means[y] + feature_noise * torch.randn(num_nodes, feature_dim, generator=g)

    train_mask = torch.zeros(num_nodes, 10, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, 10, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, 10, dtype=torch.bool)
    n_train, n_val = int(0.10 * num_nodes), int(0.20 * num_nodes)
    for s in range(10):
        perm = torch.randperm(num_nodes, generator=g)
        train_mask[perm[:n_train], s] = True
        val_mask[perm[n_train:n_train + n_val], s] = True
        test_mask[perm[n_train + n_val:], s] = True

    return Data(x=x, y=y, edge_index=edge_index, train_mask=train_mask, val_mask=val_mask,
                test_mask=test_mask, num_nodes=num_nodes)


def name(homophily: float, alpha: float) -> str:
    return f"{PREFIX}{homophily}-a{alpha}"


def parse_name(dataset: str):
    """'synthg-h0.25-a1.0' -> (homophily 0.25, alpha 1.0)."""
    h, a = dataset[len(PREFIX):].split("-a")
    return float(h), float(a)


def load(dataset: str, root: str = "data"):
    """Return ``(data, num_classes, num_features)`` with ten splits as columns of the masks."""
    homophily, alpha = parse_name(dataset)
    cache = Path(root) / "synthetic" / f"{dataset}.pt"
    if cache.exists():
        data = torch.load(cache, weights_only=False)
    else:
        data = generate(alpha, homophily=homophily)
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, cache)
    return data, int(data.y.max().item()) + 1, data.x.size(-1)
