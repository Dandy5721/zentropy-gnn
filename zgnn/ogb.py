"""Full-batch training on ogbn-arxiv and ogbn-mag (paper-cites-paper subgraph) with the official splits.

The encoders are depth-stabilized: message-passing backbones apply pre-LayerNorm residual blocks after
an input projection, APPNP propagates without edge dropout, and GCNII adds a LayerNorm per layer. In
this family "gcn" and "resgcn" therefore build the same network (a residual GCN); only their zentropy
coefficients differ. The temperature network reads h_v alone.

    python -m zgnn.ogb --dataset arxiv --backbone sgc --depth 16 --objective z --device cuda:0
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from ogb.nodeproppred import Evaluator, PygNodePropPredDataset
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch_geometric.data import Data
from torch_geometric.nn import APPNP, GATv2Conv, GCN2Conv, GCNConv, SAGEConv, SGConv
from torch_geometric.transforms import ToUndirected

from .backbones import BACKBONES, grad_checkpoint
from .config import LAMBDAS
from .models import BaselineClassifier, ZentropyClassifier
from .train import _CrossEntropy, _Zentropy, set_seed

OGB_DATASETS = ("arxiv", "mag")


@dataclass
class OGBConfig:
    dataset: str                       # "arxiv" or "mag"
    backbone: str
    objective: str = "z"
    depth: int = 2
    seed: int = 0
    device: str = "cuda"
    data_root: str = "data/ogb"
    hidden_dim: int | None = None      # None = 256 on arxiv (64 for GATv2), 128 on mag
    heads: int = 1                     # GATv2 attention heads
    dropout: float = 0.5
    lr: float = 0.005
    weight_decay: float = 0.0
    epochs: int = 500
    min_epochs: int = 100
    patience: int = 100
    eval_every: int = 5
    grad_clip: float = 5.0
    appnp_alpha: float = 0.1
    gcnii_alpha: float = 0.1
    gcnii_theta: float = 0.5
    num_temps: int = 6
    temp_min: float = 0.3
    temp_max: float = 2.5
    temp_hidden: int | None = None
    num_buckets: int = 6
    gamma: float = 0.01
    mu: float = 0.001
    temperature_mi_weight: float = 0.01
    energy_reg_weight: float = 0.01
    distill_weight: float | None = None   # lambda_anchor; None = config.LAMBDAS
    bucket_weight: float | None = None    # lambda_sub


def resolve(cfg: OGBConfig) -> OGBConfig:
    """Paper settings: the coefficient pairs of config.LAMBDAS; arxiv runs at width 256 (GATv2: width 64) and mag at width 128."""
    cfg = copy.copy(cfg)
    gatv2_arxiv = cfg.dataset == "arxiv" and cfg.backbone == "gatv2"
    if cfg.hidden_dim is None:
        cfg.hidden_dim = 128 if cfg.dataset == "mag" else 64 if gatv2_arxiv else 256
    for name, value in LAMBDAS[cfg.backbone].items():
        if getattr(cfg, name) is None:
            setattr(cfg, name, value)
    return cfg


class ResidualStack(nn.Module):
    def __init__(self, conv_type, in_dim, hidden_dim, depth, dropout, heads):
        super().__init__()
        self.input = nn.Linear(in_dim, hidden_dim)
        self.dropout = dropout
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        for _ in range(depth):
            if conv_type == "gatv2":
                conv = GATv2Conv(hidden_dim, hidden_dim, heads=heads, concat=False, dropout=0.0, add_self_loops=True)
            elif conv_type == "sage":
                conv = SAGEConv(hidden_dim, hidden_dim)
            else:
                conv = GCNConv(hidden_dim, hidden_dim)
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(self, x, edge_index):
        ckpt = grad_checkpoint(self)
        h = F.relu(self.input(x))
        for norm, conv in zip(self.norms, self.convs):
            layer = lambda t, conv=conv: F.relu(conv(F.dropout(t, p=self.dropout, training=self.training),
                                                     edge_index))
            h = h + (checkpoint(layer, norm(h), use_reentrant=False) if ckpt else layer(norm(h)))
        return h


class StableAPPNP(nn.Module):
    def __init__(self, in_dim, hidden_dim, depth, dropout, alpha):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden_dim, hidden_dim))
        self.propagate = APPNP(K=depth, alpha=alpha, dropout=0.0, cached=True)

    def forward(self, x, edge_index):
        return self.propagate(self.mlp(x), edge_index)


class StableGCNII(nn.Module):
    def __init__(self, in_dim, hidden_dim, depth, dropout, alpha, theta):
        super().__init__()
        self.input = nn.Linear(in_dim, hidden_dim)
        self.dropout = dropout
        self.convs = nn.ModuleList([GCN2Conv(hidden_dim, alpha=alpha, theta=theta, layer=i + 1, shared_weights=True)
                                    for i in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(depth)])

    def forward(self, x, edge_index):
        h0 = F.relu(self.input(x))
        h = h0
        for norm, conv in zip(self.norms, self.convs):
            h = F.relu(conv(F.dropout(norm(h), p=self.dropout, training=self.training), h0, edge_index))
        return h


def build_ogb_backbone(name, in_dim, hidden_dim, depth, dropout, heads=1, appnp_alpha=0.1, gcnii_alpha=0.1,
                       gcnii_theta=0.5):
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES}")
    if name in ("gcn", "resgcn", "gatv2", "sage"):
        return ResidualStack(name, in_dim, hidden_dim, depth, dropout, heads)
    if name == "appnp":
        return StableAPPNP(in_dim, hidden_dim, depth, dropout, appnp_alpha)
    if name == "sgc":
        return SGConv(in_dim, hidden_dim, K=depth, cached=True)
    return StableGCNII(in_dim, hidden_dim, depth, dropout, gcnii_alpha, gcnii_theta)


def load_ogbn(name, root):
    """Return ``(x, edge_index, y, split, num_classes)``. arxiv is made undirected; mag keeps the
    directed paper-cites-paper edges and ignores every other node and edge type."""
    if name == "arxiv":
        dataset = PygNodePropPredDataset(name="ogbn-arxiv", root=root, transform=ToUndirected())
        data = dataset[0]
        return data.x, data.edge_index, data.y.view(-1), dataset.get_idx_split(), dataset.num_classes
    dataset = PygNodePropPredDataset(name="ogbn-mag", root=root)
    data = dataset[0]
    split = {k: v["paper"] for k, v in dataset.get_idx_split().items()}
    return (data.x_dict["paper"], data.edge_index_dict[("paper", "cites", "paper")], data.y_dict["paper"].view(-1),
            split, dataset.num_classes)


@torch.no_grad()
def _evaluate(runner, data, split, evaluator):
    runner.model.eval()
    logits, _ = runner.predict(data)
    pred, y = logits.argmax(-1, keepdim=True), data.y.view(-1, 1)
    acc = lambda key: evaluator.eval({"y_true": y[split[key]].cpu(), "y_pred": pred[split[key]].cpu()})["acc"]
    return acc("valid"), acc("test")


def train_ogb(cfg: OGBConfig):
    """Train one model; restore the first evaluated epoch with the best validation accuracy."""
    cfg = resolve(cfg)
    set_seed(cfg.seed)
    x, edge_index, y, split, num_classes = load_ogbn(cfg.dataset, cfg.data_root)
    split = {k: v.to(cfg.device) for k, v in split.items()}
    # The training index stands in for the boolean mask of the node-classification trainer.
    data = Data(x=x, edge_index=edge_index, y=y).to(cfg.device)
    data.train_mask = split["train"]

    encoder = build_ogb_backbone(cfg.backbone, x.size(-1), cfg.hidden_dim, cfg.depth, cfg.dropout, cfg.heads,
                                 cfg.appnp_alpha, cfg.gcnii_alpha, cfg.gcnii_theta)
    if cfg.objective == "ce":
        model = BaselineClassifier(encoder, cfg.hidden_dim, num_classes, cfg.dropout).to(cfg.device)
        runner = _CrossEntropy(model, data, cfg)
    else:
        model = ZentropyClassifier(encoder, cfg.hidden_dim, num_classes, cfg.dropout, num_temps=cfg.num_temps,
                                   temp_min=cfg.temp_min, temp_max=cfg.temp_max, temperature_features="embedding",
                                   temp_hidden=cfg.temp_hidden).to(cfg.device)
        runner = _Zentropy(model, data, cfg)
    optimizer = torch.optim.Adam(runner.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    evaluator = Evaluator(name=f"ogbn-{cfg.dataset}")

    best, best_epoch, best_state = -1.0, 0, runner.state()
    epoch = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = runner.loss(data)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at epoch {epoch}")
        loss.backward()
        runner.clip(cfg.grad_clip)
        optimizer.step()
        if epoch % cfg.eval_every:
            continue
        val, _ = _evaluate(runner, data, split, evaluator)
        if val > best:
            best, best_epoch, best_state = val, epoch, runner.state()
        elif epoch >= cfg.min_epochs and epoch - best_epoch >= cfg.patience:
            break
    runner.load(best_state)
    val, test = _evaluate(runner, data, split, evaluator)
    return dict(dataset=cfg.dataset, backbone=cfg.backbone, objective=cfg.objective, depth=cfg.depth, seed=cfg.seed,
                hidden_dim=cfg.hidden_dim, distill_weight=cfg.distill_weight, bucket_weight=cfg.bucket_weight,
                val_accuracy=val, test_accuracy=test, best_epoch=best_epoch, epochs_run=epoch)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=OGB_DATASETS, required=True)
    p.add_argument("--backbone", choices=BACKBONES, required=True)
    p.add_argument("--objective", choices=("ce", "z"), default="z")
    for name, kind in (("depth", int), ("seed", int), ("device", str), ("data_root", str), ("hidden_dim", int),
                       ("heads", int), ("epochs", int), ("temp_hidden", int)):
        p.add_argument("--" + name.replace("_", "-"), type=kind, default=OGBConfig.__dataclass_fields__[name].default)
    print(json.dumps(train_ogb(OGBConfig(**vars(p.parse_args()))), sort_keys=True))


if __name__ == "__main__":
    main()
