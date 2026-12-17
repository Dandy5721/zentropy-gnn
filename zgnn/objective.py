"""Zentropy logits, the auxiliary regularizers, and the degree-quantile subgraph partition."""

from __future__ import annotations

import torch


def zentropy_logits(energy, entropy, temperature, gamma):
    """logit_c(v) = -E_c(v) / T(v) + S_c(v) - gamma * S_c(v)^2, with ``temperature`` of shape [N]; ``gamma`` is the
    coefficient 1/gamma^2 of the paper."""
    return entropy - energy / temperature.view(-1, 1) - gamma * entropy.square()


def temperature_mi_loss(q, conditional_weight=0.1):
    """Mutual-information regularizer on q(T | v): keep the marginal over anchors spread out (high
    entropy) while letting each node commit to a few anchors (low conditional entropy)."""
    marginal = q.mean(0)
    marginal_entropy = -(marginal * (marginal + 1e-12).log()).sum()
    conditional_entropy = -(q * (q + 1e-12).log()).sum(-1).mean()
    return conditional_weight * conditional_entropy - marginal_entropy


def smoothness(temperature, edge_index):
    """Mean squared temperature difference across edges."""
    src, dst = edge_index
    return (temperature[src] - temperature[dst]).square().mean()


def degree_buckets(edge_index: torch.Tensor, num_nodes: int, num_buckets: int) -> torch.Tensor:
    """Assign every node to one of ``num_buckets`` subgraphs by quantile of its in-degree. Depends on
    graph structure only (no labels), so it is the same at training and test time."""
    degree = torch.bincount(edge_index[1], minlength=num_nodes).float()
    edges = torch.quantile(degree, torch.linspace(0, 1, num_buckets + 1, device=degree.device)[1:-1])
    return torch.bucketize(degree, edges)


def bucket_temperatures(raw, temp_min, temp_max):
    """Map the free per-subgraph parameters to temperatures in [temp_min, temp_max]."""
    return temp_min + (temp_max - temp_min) * torch.sigmoid(raw)
