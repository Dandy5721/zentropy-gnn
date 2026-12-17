"""Graph classification on TUDataset benchmarks with sum pooling followed by the readout.

Protocol: stratified 10-fold cross-validation (fixed folds, random_state=0); 10% of each fold's training
part, again stratified, is held out for early stopping. Each fold is one run with model seed 0.

The zentropy readout acts on the pooled graph embedding h_G (pool-then-adapt). Its subgraph branch
gives each node the free temperature of its degree bucket and mean-pools these into a graph-level
temperature. Buckets are degree quantiles computed within each graph.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool, global_mean_pool

from .backbones import build_backbone
from .config import TU_LAMBDAS
from .models import TemperatureHead
from .objective import bucket_temperatures, degree_buckets, temperature_mi_loss, zentropy_logits

GRAPH_DATASETS = ("MUTAG", "PROTEINS", "NCI1", "IMDB-BINARY", "IMDB-MULTI")
FEATURELESS = ("IMDB-BINARY", "IMDB-MULTI")   # no node features: every node gets the constant 1


@dataclass
class GraphConfig:
    dataset: str
    backbone: str
    objective: str = "z"            # "ce" or "z"
    depth: int = 4
    fold: int = 0
    seed: int = 0
    device: str = "cuda"
    data_root: str = "data/tud"
    hidden_dim: int = 64
    dropout: float = 0.5
    lr: float = 0.01
    weight_decay: float = 5e-4
    batch_size: int = 32
    epochs: int = 200
    min_epochs: int = 30
    patience: int = 30
    grad_clip: float = 5.0
    heads: int = 1
    appnp_alpha: float = 0.1
    gcnii_alpha: float = 0.1
    gcnii_theta: float = 0.5
    num_temps: int = 6
    temp_min: float = 0.3
    temp_max: float = 2.5
    num_buckets: int = 6
    gamma: float = 0.0
    temperature_mi_weight: float = 0.1
    energy_reg_weight: float = 0.0
    distill_weight: float | None = None   # lambda_anchor; None = config.TU_LAMBDAS
    bucket_weight: float | None = None


@dataclass
class GraphResult:
    dataset: str
    backbone: str
    objective: str
    depth: int
    fold: int
    val_accuracy: float
    test_accuracy: float
    best_epoch: int
    epochs_run: int


class GraphBaselineClassifier(nn.Module):
    def __init__(self, backbone, hidden_dim, num_classes, dropout):
        super().__init__()
        self.backbone = backbone
        self.dropout = float(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index, batch, bucket_id=None):
        h_g = global_add_pool(self.backbone(x, edge_index), batch)
        return self.classifier(F.dropout(h_g, p=self.dropout, training=self.training))


class GraphZentropyClassifier(nn.Module):
    def __init__(self, backbone, hidden_dim, num_classes, dropout, num_buckets=6, num_temps=6,
                 temp_min=0.3, temp_max=2.5):
        super().__init__()
        self.backbone = backbone
        self.dropout = float(dropout)
        self.temp_min, self.temp_max = temp_min, temp_max
        self.energy_head = nn.Linear(hidden_dim, num_classes)
        self.entropy_head = nn.Linear(hidden_dim, num_classes)
        self.temperature_head = TemperatureHead(hidden_dim, hidden_dim, num_temps, temp_min, temp_max)
        nn.init.zeros_(self.energy_head.weight)
        nn.init.zeros_(self.energy_head.bias)
        self.bucket_raw_temps = nn.Parameter(torch.linspace(-1.0, 1.0, num_buckets))

    def forward(self, x, edge_index, batch, bucket_id):
        """Return graph-level ``(energy, entropy, q, expected_temperature, bucket_temperature)``."""
        h_g = global_add_pool(self.backbone(x, edge_index), batch)
        heads_h = F.dropout(h_g, p=self.dropout, training=self.training)
        energy = self.energy_head(heads_h)
        entropy = self.entropy_head(heads_h)
        q = self.temperature_head(heads_h)
        expected_temperature = q @ self.temperature_head.temperatures()
        node_t = bucket_temperatures(self.bucket_raw_temps, self.temp_min, self.temp_max)[bucket_id]
        return energy, entropy, q, expected_temperature, global_mean_pool(node_t.unsqueeze(-1), batch).squeeze(-1)


def load_graph_dataset(name, root, num_buckets=6):
    """Return ``(graphs, labels, num_features, num_classes)``; every graph carries ``bucket_id``."""
    transform = T.Constant(value=1.0, cat=False) if name in FEATURELESS else None
    dataset = TUDataset(root=root, name=name, transform=transform)
    graphs = [dataset[i] for i in range(len(dataset))]
    for g in graphs:
        g.bucket_id = degree_buckets(g.edge_index, g.num_nodes, num_buckets)
    return graphs, [int(g.y.item()) for g in graphs], dataset.num_features, dataset.num_classes


def make_folds(labels, num_folds=10, seed=0):
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(labels)), labels))


def split_train_val(train_idx, labels, val_fraction=0.1, seed=0):
    splitter = StratifiedKFold(n_splits=int(round(1 / val_fraction)), shuffle=True, random_state=seed)
    inner_train, inner_val = next(splitter.split(np.zeros(len(train_idx)), [labels[i] for i in train_idx]))
    return [train_idx[i] for i in inner_train], [train_idx[i] for i in inner_val]


def _run_epoch(model, loader, cfg, optimizer=None):
    """One pass over ``loader``; trains if ``optimizer`` is given. Returns accuracy."""
    train = optimizer is not None
    model.train(mode=train)
    total, correct = 0, 0
    for batch in loader:
        batch = batch.to(cfg.device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            out = model(batch.x, batch.edge_index, batch.batch, batch.bucket_id)
            if cfg.objective == "ce":
                logits = out
                loss = F.cross_entropy(logits, batch.y)
            else:
                energy, entropy, q, expected_temperature, bucket_t = out
                logits = zentropy_logits(energy, entropy, expected_temperature, cfg.gamma)
                logits_bucket = zentropy_logits(energy, entropy, bucket_t, cfg.gamma)
                centered = energy - energy.mean(-1, keepdim=True)
                loss_graph = F.cross_entropy(logits, batch.y)
                loss_bucket = F.cross_entropy(logits_bucket, batch.y)
                anchor = (expected_temperature - bucket_t.detach()).square().mean()
                loss = (loss_graph + cfg.bucket_weight * loss_bucket + cfg.distill_weight * anchor
                        + cfg.temperature_mi_weight * temperature_mi_loss(q)
                        + cfg.energy_reg_weight * centered.square().mean())
        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
        total += batch.y.size(0)
        correct += (logits.argmax(-1) == batch.y).sum().item()
    return correct / total


def train_fold(cfg: GraphConfig, graphs, labels, num_features, num_classes, folds) -> GraphResult:
    """Train on one cross-validation fold; restore the first epoch with the best validation accuracy."""
    cfg = copy.copy(cfg)
    for name, value in TU_LAMBDAS[cfg.backbone].items():
        if getattr(cfg, name) is None:
            setattr(cfg, name, value)
    train_full, test_idx = folds[cfg.fold]
    train_idx, val_idx = split_train_val(list(train_full), labels, seed=cfg.seed)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    loader = lambda idx, shuffle=False: DataLoader([graphs[i] for i in idx], batch_size=cfg.batch_size,
                                                   shuffle=shuffle)
    train_loader, val_loader, test_loader = loader(train_idx, shuffle=True), loader(val_idx), loader(test_idx)

    backbone = build_backbone(cfg.backbone, num_features, cfg.hidden_dim, depth=cfg.depth, dropout=cfg.dropout,
                              heads=cfg.heads, appnp_alpha=cfg.appnp_alpha, gcnii_alpha=cfg.gcnii_alpha,
                              gcnii_theta=cfg.gcnii_theta, cached=False)
    if cfg.objective == "ce":
        model = GraphBaselineClassifier(backbone, cfg.hidden_dim, num_classes, cfg.dropout)
    else:
        model = GraphZentropyClassifier(backbone, cfg.hidden_dim, num_classes, cfg.dropout, cfg.num_buckets,
                                        cfg.num_temps, cfg.temp_min, cfg.temp_max)
    model = model.to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val, best_epoch, best_state = -1.0, 0, copy.deepcopy(model.state_dict())
    epoch = 0
    for epoch in range(1, cfg.epochs + 1):
        _run_epoch(model, train_loader, cfg, optimizer=optimizer)
        val_acc = _run_epoch(model, val_loader, cfg)
        if val_acc > best_val:
            best_val, best_epoch, best_state = val_acc, epoch, copy.deepcopy(model.state_dict())
        elif epoch >= cfg.min_epochs and epoch - best_epoch >= cfg.patience:
            break
    model.load_state_dict(best_state)
    test_acc = _run_epoch(model, test_loader, cfg)
    return GraphResult(cfg.dataset, cfg.backbone, cfg.objective, cfg.depth, cfg.fold, best_val, test_acc,
                       best_epoch, epoch)
