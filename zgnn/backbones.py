"""The seven GNN encoders. Each maps (x, edge_index) to node embeddings h of width ``hidden_dim``;
``depth`` is the number of message-passing layers (or propagation steps for APPNP and SGC)."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import (APPNP, GATv2Conv, GCN2Conv, GCNConv, GINConv, GraphConv, MixHopConv, SAGEConv, SGConv,
                                TransformerConv)
from torch_geometric.nn.conv.gcn_conv import gcn_norm

BACKBONES = ("gcn", "resgcn", "gatv2", "sage", "appnp", "sgc", "gcnii")
# Further encoders of the SI, stacked like GCN: GIN (sum aggregation with a two-layer MLP), GraphConv (separate self
# and neighbor weights, mean aggregation), MixHop (powers 0-2 of the normalized adjacency), and a graph-transformer
# layer (TransformerConv).
EXTRA_BACKBONES = ("gin", "graphconv", "mixhop", "transformer")


def grad_checkpoint(module: nn.Module) -> bool:
    """Optional gradient checkpointing (environment variable ZGNN_GRAD_CHECKPOINT=1) for runs that do not fit in
    GPU memory. Each layer is recomputed in the backward pass with the same RNG state, so the result is unchanged."""
    return module.training and torch.is_grad_enabled() and os.environ.get("ZGNN_GRAD_CHECKPOINT") == "1"


class StackedBackbone(nn.Module):
    """``depth`` convolutions, each preceded by dropout and followed by ReLU (GCN, ResGCN, GATv2, SAGE).
    ResGCN adds an identity skip from the second layer on."""

    def __init__(self, convs: nn.ModuleList, dropout: float, residual: bool = False):
        super().__init__()
        self.convs = convs
        self.dropout = float(dropout)
        self.residual = residual

    def forward(self, x, edge_index):
        ckpt = grad_checkpoint(self)
        h = x
        for index, conv in enumerate(self.convs):
            previous = h
            layer = lambda t, conv=conv: F.relu(conv(F.dropout(t, p=self.dropout, training=self.training),
                                                     edge_index))
            h = checkpoint(layer, h, use_reentrant=False) if ckpt else layer(h)
            if self.residual and index > 0:
                h = h + previous
        return h


class MixHopLayer(nn.Module):
    """MixHop over powers 0, 1 and 2 of the normalized adjacency, projected back to the hidden width."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv = MixHopConv(in_dim, out_dim, powers=[0, 1, 2])
        self.lin = nn.Linear(3 * out_dim, out_dim)

    def forward(self, x, edge_index):
        return self.lin(self.conv(x, edge_index))


class PerStepAPPNP(APPNP):
    """Personalized-PageRank propagation with a fresh edge-dropout mask at every step, as in the reference PPNP.

    PyG's ``APPNP`` (2.7.0) writes the dropped edge weights back to ``edge_weight`` inside its K-step loop, so the masks
    compound across steps (an edge survives step k with probability (1-p)^k). Here the cached normalized weights are
    dropped independently at each step."""

    def forward(self, x, edge_index, edge_weight=None):
        assert isinstance(edge_index, Tensor) and not edge_index.is_sparse
        if self.normalize:
            cache = self._cached_edge_index
            if cache is None:
                edge_index, edge_weight = gcn_norm(edge_index, edge_weight, x.size(self.node_dim), False,
                                                   self.add_self_loops, self.flow, dtype=x.dtype)
                if self.cached:
                    self._cached_edge_index = (edge_index, edge_weight)
            else:
                edge_index, edge_weight = cache[0], cache[1]
        h = x
        for _ in range(self.K):
            w = edge_weight
            if self.dropout > 0 and self.training:
                w = F.dropout(edge_weight, p=self.dropout)
            x = self.propagate(edge_index, x=x, edge_weight=w)
            x = x * (1 - self.alpha)
            x = x + self.alpha * h
        return x


class APPNPBackbone(nn.Module):
    """Two-layer feature transform followed by ``depth`` steps of personalized-PageRank propagation."""

    def __init__(self, in_dim, hidden_dim, depth, dropout, alpha, cached=True):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.propagation = PerStepAPPNP(K=depth, alpha=alpha, dropout=dropout, cached=cached)
        self.dropout = float(dropout)

    def forward(self, x, edge_index):
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.propagation(self.lin2(h), edge_index)


class SGCBackbone(nn.Module):
    def __init__(self, in_dim, hidden_dim, depth, cached=True):
        super().__init__()
        self.conv = SGConv(in_dim, hidden_dim, K=depth, cached=cached)

    def forward(self, x, edge_index):
        return F.relu(self.conv(x, edge_index))


class GCNIIBackbone(nn.Module):
    def __init__(self, in_dim, hidden_dim, depth, dropout, alpha, theta):
        super().__init__()
        self.input = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList([
            GCN2Conv(hidden_dim, alpha=alpha, theta=theta, layer=i + 1, shared_weights=True, normalize=True)
            for i in range(depth)
        ])
        self.dropout = float(dropout)

    def forward(self, x, edge_index):
        h0 = F.relu(self.input(F.dropout(x, p=self.dropout, training=self.training)))
        h = h0
        for conv in self.convs:
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = F.relu(conv(h, h0, edge_index))
        return h


def build_backbone(name: str, in_dim: int, hidden_dim: int, depth: int = 2, dropout: float = 0.5,
                   heads: int = 1, appnp_alpha: float = 0.1, gcnii_alpha: float = 0.1,
                   gcnii_theta: float = 0.5, cached: bool = True) -> nn.Module:
    """``cached=True`` caches the normalized adjacency of APPNP and SGC; it must be False when the
    graph changes between calls (mini-batches of graphs)."""
    name = name.lower()
    if name not in BACKBONES + EXTRA_BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES + EXTRA_BACKBONES}")
    if depth < 1:
        raise ValueError("depth must be at least one")
    dims = [in_dim] + [hidden_dim] * depth
    if name in ("gcn", "resgcn"):
        convs = nn.ModuleList([GCNConv(dims[i], dims[i + 1]) for i in range(depth)])
        return StackedBackbone(convs, dropout, residual=name == "resgcn")
    if name == "gatv2":
        # Attention-coefficient dropout stays 0: feature dropout is applied by StackedBackbone, as for
        # every other backbone.
        convs = nn.ModuleList([GATv2Conv(dims[i], dims[i + 1], heads=heads, concat=False, dropout=0.0,
                                         add_self_loops=True) for i in range(depth)])
        return StackedBackbone(convs, dropout)
    if name == "sage":
        convs = nn.ModuleList([SAGEConv(dims[i], dims[i + 1]) for i in range(depth)])
        return StackedBackbone(convs, dropout)
    if name == "gin":
        convs = nn.ModuleList([GINConv(nn.Sequential(nn.Linear(dims[i], dims[i + 1]), nn.ReLU(),
                                                     nn.Linear(dims[i + 1], dims[i + 1])), train_eps=True)
                               for i in range(depth)])
        return StackedBackbone(convs, dropout)
    if name == "graphconv":
        convs = nn.ModuleList([GraphConv(dims[i], dims[i + 1], aggr="mean") for i in range(depth)])
        return StackedBackbone(convs, dropout)
    if name == "mixhop":
        convs = nn.ModuleList([MixHopLayer(dims[i], dims[i + 1]) for i in range(depth)])
        return StackedBackbone(convs, dropout)
    if name == "transformer":
        convs = nn.ModuleList([TransformerConv(dims[i], dims[i + 1], heads=heads, concat=False, dropout=0.0)
                               for i in range(depth)])
        return StackedBackbone(convs, dropout)
    if name == "appnp":
        return APPNPBackbone(in_dim, hidden_dim, depth, dropout, appnp_alpha, cached)
    if name == "sgc":
        return SGCBackbone(in_dim, hidden_dim, depth, cached)
    return GCNIIBackbone(in_dim, hidden_dim, depth, dropout, gcnii_alpha, gcnii_theta)
