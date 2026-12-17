"""Cross-entropy and zentropy under the baseline protocol of Platonov et al. (2023).

Encoders (their ResNet, GCN, SAGE, GAT, GAT-sep, GT and GT-sep): input linear -> dropout -> GELU, ``depth`` residual
blocks (pre-LayerNorm -> module -> add), output LayerNorm. GCN uses symmetric degree normalization, SAGE concatenates
a node with the mean of its neighbors, GAT/GAT-sep use LeakyReLU(0.2) edge scores from separate source and
destination projections (-sep concatenates the node's own projection with the message), GT/GT-sep use scaled
dot-product attention followed by a feed-forward block. Every feed-forward block is
Linear -> dropout -> GELU -> Linear -> dropout. No self-loops are added.

Training: AdamW (learning rate 3e-5, no weight decay), 1000 full-batch steps, evaluation after every step, and the
test metric at the step with the best validation metric (ties: lower validation loss). Accuracy on the multi-class
graphs, ROC AUC on the binary ones (minesweeper, tolokers, questions, genius), from a two-way softmax.

``ce`` is their model unchanged (encoder + output linear). ``z`` replaces the output linear with the zentropy readout
and trains it with the objective of zgnn/train.py (node-wise branch, subgraph branch weighted by ``lam_sub``,
anchoring weighted by ``lam_anchor``, the three auxiliary penalties). ``lin_s`` is cross-entropy with a linear head
on [h_v, s_v].

    python -m zgnn.platonov --dataset roman-empire --model GAT-sep --objective z --device cuda:0
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import zlib
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn.functional as F
from torch import nn

from .config import dataset_defaults
from .data import load_node_dataset
from .models import BaselineClassifier, ZentropyClassifier
from .objective import bucket_temperatures, degree_buckets, smoothness, temperature_mi_loss, zentropy_logits
from .train import set_seed

MODELS = ("GCN", "SAGE", "GAT", "GAT-sep", "GT", "GT-sep", "ResNet")
BINARY = ("minesweeper", "tolokers", "questions", "genius")

# (lambda_sub, lambda_anchor) per model. "calibrated": best validation metric pooled over the five benchmarks of
# Platonov et al. from {0.25, 1, 4} x {0.25, 1}. "inherited": the pair of the nearest main-table backbone.
PAIRS = {
    "calibrated": {"GCN": (0.25, 1.0), "SAGE": (1.0, 0.25), "GAT": (0.25, 1.0), "GAT-sep": (0.25, 1.0),
                   "GT": (4.0, 1.0), "GT-sep": (1.0, 1.0), "ResNet": (4.0, 0.25)},
    "inherited": {"GCN": (2.0, 0.25), "SAGE": (4.0, 0.25), "GAT": (4.0, 0.25), "GAT-sep": (4.0, 0.25),
                  "GT": (4.0, 0.25), "GT-sep": (4.0, 0.25), "ResNet": (2.0, 0.25)},
}


# ------------------------------------------------------------------------------------------------ encoders
class Graph:
    """Sparse views of an undirected graph (rows: aggregating nodes, columns: their neighbors)."""

    def __init__(self, edge_index: torch.Tensor, num_nodes: int):
        from torch_sparse import SparseTensor
        row, col = edge_index[1], edge_index[0]
        perm = torch.argsort(row * num_nodes + col)
        self.row, self.col, self.n = row[perm], col[perm], int(num_nodes)
        self.base = SparseTensor(row=self.row, col=self.col, sparse_sizes=(self.n, self.n), is_sorted=True)
        self.base.csr(); self.base.storage.csr2csc(); self.base.storage.colptr()
        deg = torch.bincount(self.row, minlength=self.n).to(torch.float)
        self.deg = deg
        self.gcn = self.base.set_value(1.0 / (deg[self.row].clamp_min(1.0) * deg[self.col].clamp_min(1.0)).sqrt(),
                                       layout="coo")
        self.mean = self.base.set_value(1.0 / deg[self.row].clamp_min(1.0), layout="coo")

    @staticmethod
    def spmm(adj, x):
        from torch_sparse import matmul
        return matmul(adj, x)

    def attention(self, probs: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """probs: [E, H] edge weights in this graph's edge order; values: [N, H, d] -> [N, H, d]."""
        from torch_sparse import matmul
        return torch.stack([matmul(self.base.set_value(probs[:, h], layout="coo"), values[:, h])
                            for h in range(probs.size(1))], dim=1)

    def softmax(self, scores: torch.Tensor) -> torch.Tensor:
        from torch_geometric.utils import softmax
        return softmax(scores, self.row, num_nodes=self.n)


def _norm(kind: str, dim: int) -> nn.Module:
    if kind == "LayerNorm":
        return nn.LayerNorm(dim)
    if kind == "BatchNorm":
        return nn.BatchNorm1d(dim)
    if kind == "None":
        return nn.Identity()
    raise ValueError(f"unknown normalization {kind!r}")


class FeedForward(nn.Module):
    def __init__(self, dim, mult, heads, dropout, in_mult=1):
        super().__init__()
        self.linear_1 = nn.Linear(int(dim * in_mult), int(dim * mult))
        self.dropout_1 = nn.Dropout(dropout)
        self.act = nn.GELU()
        self.linear_2 = nn.Linear(int(dim * mult), dim)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, g, x):
        return self.dropout_2(self.linear_2(self.act(self.dropout_1(self.linear_1(x)))))


class GCNModule(nn.Module):
    def __init__(self, dim, mult, heads, dropout):
        super().__init__()
        self.ff = FeedForward(dim, mult, heads, dropout)

    def forward(self, g, x):
        return self.ff(g, g.spmm(g.gcn, x))


class SAGEModule(nn.Module):
    def __init__(self, dim, mult, heads, dropout):
        super().__init__()
        self.ff = FeedForward(dim, mult, heads, dropout, in_mult=2)

    def forward(self, g, x):
        return self.ff(g, torch.cat((x, g.spmm(g.mean, x)), dim=1))


class GATModule(nn.Module):
    def __init__(self, dim, mult, heads, dropout, sep=False):
        super().__init__()
        if dim % heads:
            raise ValueError("hidden dim must be divisible by the number of heads")
        self.heads, self.head_dim, self.sep = heads, dim // heads, sep
        self.input_linear = nn.Linear(dim, dim)
        self.attn_u = nn.Linear(dim, heads)                 # source
        self.attn_v = nn.Linear(dim, heads, bias=False)     # destination
        self.act = nn.LeakyReLU(negative_slope=0.2)
        self.ff = FeedForward(dim, mult, heads, dropout, in_mult=2 if sep else 1)

    def forward(self, g, x):
        x = self.input_linear(x)
        scores = self.act(self.attn_u(x)[g.col] + self.attn_v(x)[g.row])
        probs = g.softmax(scores)
        message = g.attention(probs, x.view(-1, self.heads, self.head_dim)).reshape(-1, self.heads * self.head_dim)
        return self.ff(g, torch.cat((x, message), dim=1) if self.sep else message)


def _edge_dot(q, k, col, row):
    """Per-edge dot products; the gathered [E, H, d] operands are recomputed in the backward pass, which keeps the
    attention models within GPU memory on graphs with ~10^6 edges."""
    def dot(q_, k_):
        return (q_[col] * k_[row]).sum(-1)
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
        from torch.utils.checkpoint import checkpoint
        return checkpoint(dot, q, k, use_reentrant=False)
    return dot(q, k)


class TransformerAttention(nn.Module):
    def __init__(self, dim, mult, heads, dropout, sep=False):
        super().__init__()
        if dim % heads:
            raise ValueError("hidden dim must be divisible by the number of heads")
        self.heads, self.head_dim, self.sep = heads, dim // heads, sep
        self.query, self.key, self.value = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.output = nn.Linear(dim * 2 if sep else dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, g, x):
        q = self.query(x).view(-1, self.heads, self.head_dim)
        k = self.key(x).view(-1, self.heads, self.head_dim)
        v = self.value(x).view(-1, self.heads, self.head_dim)
        scores = _edge_dot(q, k, g.col, g.row) / self.head_dim ** 0.5
        probs = g.softmax(scores)
        message = g.attention(probs, v).reshape(-1, self.heads * self.head_dim)
        return self.dropout(self.output(torch.cat((x, message), dim=1) if self.sep else message))


MODULES = {
    "ResNet": (FeedForward,),
    "GCN": (GCNModule,),
    "SAGE": (SAGEModule,),
    "GAT": (GATModule,),
    "GAT-sep": (lambda *a: GATModule(*a, sep=True),),
    "GT": (TransformerAttention, FeedForward),
    "GT-sep": (lambda *a: TransformerAttention(*a, sep=True), FeedForward),
}


class Residual(nn.Module):
    def __init__(self, module, dim, norm):
        super().__init__()
        self.norm = _norm(norm, dim)
        self.module = module

    def forward(self, g, x):
        return x + self.module(g, self.norm(x))


class PlatonovEncoder(nn.Module):
    """Their model without the output linear: returns the output-normalized node representation."""

    def __init__(self, model: str, in_dim: int, hidden_dim: int = 512, num_layers: int = 5, heads: int = 8,
                 dropout: float = 0.2, norm: str = "LayerNorm", mult: float = 1.0):
        super().__init__()
        if model not in MODULES:
            raise ValueError(f"unknown model {model!r}; choose from {MODELS}")
        self.model, self.hidden_dim = model, int(hidden_dim)
        self.input_linear = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()
        self.blocks = nn.ModuleList([Residual(make(hidden_dim, mult, heads, dropout), hidden_dim, norm)
                                     for _ in range(num_layers) for make in MODULES[model]])
        self.output_norm = _norm(norm, hidden_dim)
        self._graph = None

    def graph(self, edge_index: torch.Tensor, num_nodes: int) -> Graph:
        if self._graph is None or self._graph[0] is not edge_index:
            self._graph = (edge_index, Graph(edge_index, num_nodes))
        return self._graph[1]

    def forward(self, x, edge_index):
        g = self.graph(edge_index, x.size(0))
        x = self.act(self.dropout(self.input_linear(x)))
        for block in self.blocks:
            x = block(g, x)
        return self.output_norm(x)

    def structure_features(self, h, edge_index):
        """Standardized log-degree and 1 - cos(h_v, mean of neighbors' h), as in ZentropyClassifier, computed with
        sparse products."""
        g = self.graph(edge_index, h.size(0))
        disagreement = 1.0 - F.cosine_similarity(h, g.spmm(g.mean, h), dim=-1, eps=1e-8)
        log_degree = torch.log1p(g.deg.clamp_min(1.0))
        log_degree = (log_degree - log_degree.mean()) / (log_degree.std() + 1e-6)
        return torch.stack((log_degree, disagreement), dim=-1)


class StructureLinear(nn.Module):
    """Cross-entropy with a linear head on [h_v, s_v] (no dropout before the head, as in their model)."""

    def __init__(self, encoder, hidden_dim, num_classes):
        super().__init__()
        self.backbone = encoder
        self.classifier = nn.Linear(hidden_dim + 2, num_classes)

    def forward(self, x, edge_index):
        h = self.backbone(x, edge_index)
        return self.classifier(torch.cat((h, self.backbone.structure_features(h, edge_index)), dim=-1))


# ------------------------------------------------------------------------------------------------ labels
def _subsample(mask, y, frac, g):
    """Keep a class-stratified fraction of the nodes in ``mask`` (at least one per class)."""
    keep = torch.zeros_like(mask)
    idx = torch.nonzero(mask, as_tuple=True)[0]
    for c in torch.unique(y[idx]):
        members = idx[y[idx] == c]
        n = max(1, int(round(frac * members.numel())))
        keep[members[torch.randperm(members.numel(), generator=g)[:n]]] = True
    return keep


def reduce_labels(data, num_classes, dataset, split, label_fraction=None, label_noise=None):
    """Label scarcity: keep ``label_fraction`` of the training and validation nodes (class-stratified). Label noise:
    replace ``label_noise`` of the training labels by a uniformly random other class. The test split is unchanged.
    The draw depends only on (dataset, split, fraction, noise), so all objectives see the same labels."""
    salt = f"{dataset}|{split}|{'' if label_fraction is None else label_fraction}|{'' if label_noise is None else label_noise}"
    g = torch.Generator().manual_seed(zlib.crc32(salt.encode()))
    if label_fraction is not None:
        data.train_mask = _subsample(data.train_mask, data.y, float(label_fraction), g)
        data.val_mask = _subsample(data.val_mask, data.y, float(label_fraction), g)
    if label_noise is not None:
        tr = torch.nonzero(data.train_mask, as_tuple=True)[0]
        flip = tr[torch.rand(tr.numel(), generator=g) < float(label_noise)]
        shift = torch.randint(1, num_classes, (flip.numel(),), generator=g)
        data.y = data.y.clone()
        data.y[flip] = (data.y[flip] + shift) % num_classes
    return data


def long_tail(data, num_classes, dataset, split, ratio):
    """Long-tailed training labels: classes ranked by training count, the largest keeps all its nodes and the class of
    rank k keeps n_0 * ratio^(-k / (C - 1)) of them. Validation and test splits are unchanged."""
    g = torch.Generator().manual_seed(zlib.crc32(f"im1|{dataset}|{split}|{ratio}".encode()))   # fixed salt: it determines which nodes are kept
    idx = torch.nonzero(data.train_mask, as_tuple=True)[0]
    counts = torch.bincount(data.y[idx], minlength=num_classes)
    order = torch.argsort(counts, descending=True)
    keep = torch.zeros_like(data.train_mask)
    for rank, c in enumerate(order.tolist()):
        members = idx[data.y[idx] == c]
        if members.numel() == 0:
            continue
        n = max(1, min(members.numel(),
                       int(round(counts[order[0]].item() * float(ratio) ** (-rank / max(num_classes - 1, 1))))))
        keep[members[torch.randperm(members.numel(), generator=g)[:n]]] = True
    data.train_mask = keep
    return data


# ------------------------------------------------------------------------------------------------ training
@dataclass
class PlatonovConfig:
    dataset: str
    model: str
    objective: str = "z"                 # "ce", "z" or "lin_s"
    seed: int = 0                        # also selects the split
    device: str = "cuda"
    data_root: str = "data"
    hidden_dim: int = 512
    depth: int = 5
    heads: int = 8
    dropout: float = 0.2
    norm: str = "LayerNorm"
    mult: float = 1.0
    lr: float = 3e-5
    weight_decay: float = 0.0
    steps: int = 1000
    eval_every: int = 1
    grad_clip: float = 0.0
    lam_sub: float | None = None         # None: the calibrated pair of PAIRS
    lam_anchor: float | None = None
    num_temps: int = 6
    temp_min: float = 0.3
    temp_max: float = 2.5
    temp_hidden: int | None = None
    num_buckets: int = 6
    label_fraction: float | None = None  # label scarcity (reduce_labels)
    label_noise: float | None = None     # label noise (reduce_labels)
    imbalance: int | None = None         # long-tailed training labels with this largest-to-smallest ratio
    balanced: bool = False               # select and report balanced accuracy (mean per-class recall)
    logit_adjust: bool = False           # add the log class prior of the training labels to the training logits


@dataclass
class PlatonovResult:
    dataset: str
    model: str
    objective: str
    seed: int
    metric: str
    val_metric: float
    test_metric: float
    val_loss: float
    best_step: int
    steps_run: int
    mean_temperature: float | None
    std_temperature: float | None


def metric_of(logits, y, mask, binary, balanced=False):
    if binary:
        from sklearn.metrics import roc_auc_score
        prob = torch.softmax(logits[mask], dim=-1)[:, 1]
        return float(roc_auc_score(y[mask].cpu().numpy(), prob.detach().cpu().numpy()))
    pred, target = logits[mask].argmax(-1), y[mask]
    if balanced:
        return float(torch.stack([(pred[target == c] == c).float().mean() for c in torch.unique(target)]).mean())
    return (pred == target).float().mean().item()


def build(cfg: PlatonovConfig, in_dim: int, num_classes: int) -> nn.Module:
    encoder = PlatonovEncoder(cfg.model, in_dim, cfg.hidden_dim, cfg.depth, cfg.heads, cfg.dropout, cfg.norm, cfg.mult)
    if cfg.objective == "lin_s":
        return StructureLinear(encoder, cfg.hidden_dim, num_classes)
    if cfg.objective == "ce":
        return BaselineClassifier(encoder, cfg.hidden_dim, num_classes, dropout=0.0)
    if cfg.objective != "z":
        raise ValueError("objective must be 'ce', 'z' or 'lin_s'")
    model = ZentropyClassifier(encoder, cfg.hidden_dim, num_classes, dropout=0.0, num_temps=cfg.num_temps,
                               temp_min=cfg.temp_min, temp_max=cfg.temp_max,
                               temperature_features=dataset_defaults(cfg.dataset)["temperature_features"],
                               temp_hidden=cfg.temp_hidden)
    model.structure_features = encoder.structure_features
    return model


def train(cfg: PlatonovConfig, return_model: bool = False):
    if cfg.objective == "z" and (cfg.lam_sub is None or cfg.lam_anchor is None):
        cfg = copy.copy(cfg)
        cfg.lam_sub, cfg.lam_anchor = PAIRS["calibrated"][cfg.model]
    set_seed(cfg.seed)
    data, num_classes, in_dim = load_node_dataset(cfg.dataset, root=cfg.data_root, split=cfg.seed)
    if cfg.label_fraction is not None or cfg.label_noise is not None:
        data = reduce_labels(data, num_classes, cfg.dataset, cfg.seed, cfg.label_fraction, cfg.label_noise)
    if cfg.imbalance is not None:
        data = long_tail(data, num_classes, cfg.dataset, cfg.seed, cfg.imbalance)
    data = data.to(cfg.device)
    defaults = dataset_defaults(cfg.dataset)
    binary = cfg.dataset in BINARY
    z = cfg.objective == "z"
    model = build(cfg, in_dim, num_classes).to(cfg.device)
    params = list(model.parameters())
    if z:
        bucket_id = degree_buckets(data.edge_index, data.x.size(0), cfg.num_buckets)
        bucket_raw = torch.nn.Parameter(torch.linspace(-1.0, 1.0, cfg.num_buckets, device=cfg.device))
        params.append(bucket_raw)
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    gamma = defaults["gamma"]
    train_mask, y = data.train_mask, data.y
    log_prior = None
    if cfg.logit_adjust:
        counts = torch.bincount(y[train_mask], minlength=num_classes).to(torch.float).clamp_min(1.0)
        log_prior = torch.log(counts / counts.sum())

    def forward():
        out = model(data.x, data.edge_index)
        if not z:
            return out, None
        energy, entropy, q, temps, T = out
        return zentropy_logits(energy, entropy, T, gamma), out

    @torch.no_grad()
    def evaluate():
        model.eval()
        logits, out = forward()
        val_loss = F.cross_entropy(logits[data.val_mask], y[data.val_mask]).item()
        val = metric_of(logits, y, data.val_mask, binary, cfg.balanced)
        test = metric_of(logits, y, data.test_mask, binary, cfg.balanced)
        T = out[-1] if out is not None else None
        return val_loss, val, test, (None if T is None else T.mean().item()), (None if T is None else T.std().item())

    best = dict(val=-math.inf, val_loss=math.inf, test=math.nan, step=0, tmean=None, tstd=None)
    best_state = copy.deepcopy(model.state_dict())
    best_bucket = bucket_raw.detach().clone() if z else None
    step = 0
    for step in range(1, cfg.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits, out = forward()
        loss = F.cross_entropy((logits + log_prior)[train_mask] if log_prior is not None else logits[train_mask],
                               y[train_mask])
        if z:
            energy, entropy, q, temps, T = out
            bucket_t = bucket_temperatures(bucket_raw, cfg.temp_min, cfg.temp_max)[bucket_id]
            logits_bucket = zentropy_logits(energy, entropy, bucket_t, gamma)
            if log_prior is not None:
                logits_bucket = logits_bucket + log_prior
            centered = energy[train_mask] - energy[train_mask].mean(-1, keepdim=True)
            loss = (loss
                    + cfg.lam_sub * F.cross_entropy(logits_bucket[train_mask], y[train_mask])
                    + cfg.lam_anchor * (T[train_mask] - bucket_t[train_mask].detach()).square().mean()
                    + defaults["mu"] * smoothness(T, data.edge_index)
                    + defaults["temperature_mi_weight"] * temperature_mi_loss(q)
                    + defaults["energy_reg_weight"] * centered.square().mean())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at step {step}")
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        optimizer.step()
        if step % cfg.eval_every and step != cfg.steps:
            continue
        val_loss, val, test, tmean, tstd = evaluate()
        if val > best["val"] or (val == best["val"] and val_loss < best["val_loss"]):
            best = dict(val=val, val_loss=val_loss, test=test, step=step, tmean=tmean, tstd=tstd)
            if return_model:
                best_state = copy.deepcopy(model.state_dict())
                if z:
                    best_bucket = bucket_raw.detach().clone()
    if return_model:
        model.load_state_dict(best_state)
        if z:
            bucket_raw.data.copy_(best_bucket)
    result = PlatonovResult(cfg.dataset, cfg.model, cfg.objective, cfg.seed, "roc_auc" if binary else "accuracy",
                            best["val"], best["test"], best["val_loss"], best["step"], step, best["tmean"], best["tstd"])
    return (result, model, data) if return_model else result


def make_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--objective", choices=("ce", "z", "lin_s"), default="z")
    types = {"int": int, "float": float, "str": str}
    for f in fields(PlatonovConfig):
        if f.name in ("dataset", "model", "objective"):
            continue
        kind = str(f.type).split(" | ")[0]
        if kind == "bool":
            p.add_argument("--" + f.name.replace("_", "-"), action="store_true")
        else:
            p.add_argument("--" + f.name.replace("_", "-"), type=types[kind], default=f.default)
    return p


def main():
    print(json.dumps(asdict(train(PlatonovConfig(**vars(make_parser().parse_args())))), sort_keys=True))


if __name__ == "__main__":
    main()
