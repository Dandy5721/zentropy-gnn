"""ogbn-products (2,449,029 nodes, 61.9M undirected edges): cross-entropy (``ce``) and zentropy (``z``).

Two training regimes, chosen by the backbone:

* Neighbor-sampled (GCN, ResGCN, SAGE; L <= 3). Mini-batches of 1024 training nodes with fanouts
  (15, 10, 5)[:L]. Validation and test use exact layer-wise inference: one layer at a time over all
  nodes with every neighbor, buffering each layer's output on the CPU.
* Full-graph (APPNP, SGC). The symmetric normalized adjacency is a sparse CSR matrix and propagation
  is a sparse-dense matmul, so no [num_edges, hidden] message tensor is ever built. SGC precomputes
  A^L x once and trains only the readout on it.

Unlike ``zgnn.models``, the readout reads h_v without dropout and the temperature network reads h_v
alone (no structural descriptor). Zentropy adds the subgraph branch and the anchoring term of
``zgnn.train`` with the coefficient pairs of ``config.LAMBDAS``.

Neighbor sampling needs torch-sparse or pyg-lib, which draw different samples; the paper used
torch-sparse 0.6.18 without pyg-lib.

    python -m zgnn.products --backbone sage --depth 2 --objective z --device cuda:0
"""

from __future__ import annotations

import argparse
import copy
import functools
import gc
import json
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn.functional as F
from ogb.nodeproppred import PygNodePropPredDataset
from torch import nn
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import degree

from .config import LAMBDAS
from .models import TemperatureHead
from .objective import bucket_temperatures, degree_buckets, smoothness, temperature_mi_loss, zentropy_logits
from .train import set_seed

SAMPLED = ("gcn", "resgcn", "sage")
FULL_GRAPH = ("appnp", "sgc")
BACKBONES = SAMPLED + FULL_GRAPH
DEPTHS = {"gcn": (2, 3), "resgcn": (2, 3), "sage": (2, 3), "appnp": (2, 4, 8, 16), "sgc": (2, 4, 8, 16)}

# Shared by both objectives within a regime (the temperature MI weight only matters for zentropy).
REGIME_DEFAULTS = {
    "sampled": dict(hidden_dim=256, lr=0.003, epochs=50, min_epochs=20, patience=10, temperature_mi_weight=0.05),
    "full_graph": dict(hidden_dim=128, lr=0.005, epochs=200, min_epochs=50, patience=30,
                       temperature_mi_weight=0.01),
}


@dataclass
class ProductsConfig:
    backbone: str
    objective: str = "z"                  # "ce" or "z"
    depth: int = 2
    seed: int = 0
    device: str = "cuda"
    data_root: str = "data/ogb"
    eval_every: int = 5
    dropout: float = 0.5
    weight_decay: float = 0.0
    grad_clip: float = 5.0
    gamma: float = 0.01
    energy_reg_weight: float = 0.01
    mu: float = 0.001                     # temperature smoothness; full-graph regime only
    num_temps: int = 6
    temp_min: float = 0.3
    temp_max: float = 2.5
    num_buckets: int = 6                  # K, number of degree-quantile subgraphs
    appnp_alpha: float = 0.1
    batch_size: int = 1024                # batch_size through workers: neighbor-sampled regime only
    inference_batch_size: int = 4096
    fanouts: str | None = None            # one per layer, e.g. "15,10"; None = (15, 10, 5)[:depth]
    # Sampler processes. None = 6 for ce and 0 for z, the setting of the paper's runs (the zentropy runs were made
    # without sampler processes because of host-memory limits). The number changes which neighborhoods are drawn for a
    # seed, not their distribution; pass --workers to use the same number for both objectives.
    workers: int | None = None
    cpu_threads: int = 8                  # torch.set_num_threads cap for the main process
    # None = regime default (REGIME_DEFAULTS) / backbone default (config.LAMBDAS)
    hidden_dim: int | None = None
    lr: float | None = None
    epochs: int | None = None
    min_epochs: int | None = None
    patience: int | None = None
    temperature_mi_weight: float | None = None
    distill_weight: float | None = None   # lambda_anchor; None = config.LAMBDAS
    bucket_weight: float | None = None    # lambda_sub


@dataclass
class Result:
    backbone: str
    objective: str
    depth: int
    seed: int
    val_accuracy: float
    test_accuracy: float
    best_epoch: int
    epochs_run: int


def resolve(cfg: ProductsConfig) -> ProductsConfig:
    """Fill every ``None`` field from the regime and backbone defaults."""
    if cfg.backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {cfg.backbone!r}; choose from {BACKBONES}")
    if cfg.objective not in ("ce", "z"):
        raise ValueError("objective must be 'ce' or 'z'")
    cfg = copy.copy(cfg)
    regime = "sampled" if cfg.backbone in SAMPLED else "full_graph"
    for name, value in REGIME_DEFAULTS[regime].items():
        if getattr(cfg, name) is None:
            setattr(cfg, name, value)
    for name, value in LAMBDAS[cfg.backbone].items():
        if getattr(cfg, name) is None:
            setattr(cfg, name, value)
    if regime == "sampled" and cfg.workers is None:
        cfg.workers = 6 if cfg.objective == "ce" else 0
    if regime == "sampled" and cfg.fanouts is None:
        cfg.fanouts = ",".join(map(str, (15, 10, 5)[:cfg.depth]))
    return cfg


@functools.lru_cache(maxsize=1)
def load_products(root: str):
    """Return ``(data, split, num_classes)``; cached so that a grid run reads the dataset once."""
    dataset = PygNodePropPredDataset(name="ogbn-products", root=root)
    return dataset[0], dataset.get_idx_split(), dataset.num_classes


def accuracy(pred, y, index):
    """Fraction of the ``index`` nodes predicted correctly (the value the ogbn Evaluator returns)."""
    return int((pred[index] == y[index]).sum()) / index.numel()


class _Readout(nn.Module):
    """CE: a linear classifier on h. Z: energy and entropy heads and the temperature network on h."""

    def _build_readout(self, in_dim, temp_hidden, num_classes, objective, num_temps, temp_min, temp_max):
        self.objective = objective
        if objective == "ce":
            self.classifier = nn.Linear(in_dim, num_classes)
            return
        self.energy_head = nn.Linear(in_dim, num_classes)
        self.entropy_head = nn.Linear(in_dim, num_classes)
        self.temperature_head = TemperatureHead(in_dim, temp_hidden, num_temps, temp_min, temp_max)
        nn.init.zeros_(self.energy_head.weight)
        nn.init.zeros_(self.energy_head.bias)

    def heads(self, h):
        """CE: logits. Z: ``(energy, entropy, q, expected_temperature)``."""
        if self.objective == "ce":
            return self.classifier(h)
        energy, entropy = self.energy_head(h), self.entropy_head(h)
        q = self.temperature_head(h)
        return energy, entropy, q, q @ self.temperature_head.temperatures()

    def logits(self, h, gamma):
        out = self.heads(h)
        return out if self.objective == "ce" else zentropy_logits(out[0], out[1], out[3], gamma)


# ----------------------------------------------------------------------------------------------------
# Neighbor-sampled regime: GCN, ResGCN, SAGE
# ----------------------------------------------------------------------------------------------------

def corrected_gcn_graph(edge_index, n_id, num_nodes, deg_inv_sqrt, true_degree):
    """Self-loops and GCN edge weights for a sampled subgraph whose local node i is global node n_id[i].

    PyG's GCNConv would normalize with degrees counted inside the subgraph, which are capped by the
    fanout during training but are the true degrees at full-neighbor inference. Here an edge u -> v
    instead weighs
        (d_u + 1)^-1/2 (d_v + 1)^-1/2 * max(1, d_v / s_v),
    with d the true full-graph in-degree and s_v the number of edges v received in this subgraph: the
    ratio rescales a sampled neighbor sum to an unbiased estimate of the full one, and is 1 at
    full-neighbor inference. Self-loops weigh (d_v + 1)^-1.
    """
    dinv = deg_inv_sqrt[n_id]
    src, dst = edge_index
    sampled = degree(dst, num_nodes=num_nodes, dtype=torch.float32)
    # Only nodes that received edges are ever read through dst, so clamping `sampled` changes nothing.
    ratio = (true_degree[n_id] / sampled.clamp(min=1.0)).clamp(min=1.0)
    loop = torch.arange(num_nodes, device=edge_index.device)
    return (torch.cat([edge_index, torch.stack([loop, loop], dim=0)], dim=1),
            torch.cat([dinv[src] * dinv[dst] * ratio[dst], dinv.pow(2)], dim=0))


class SampledStack(_Readout):
    """``depth`` GCN or SAGE layers, each preceded by dropout and followed by ReLU; ResGCN adds an
    identity skip from the second layer on. GCN layers use :func:`corrected_gcn_graph`."""

    def __init__(self, backbone, in_dim, hidden_dim, num_classes, depth, dropout, objective,
                 true_degree=None, num_temps=6, temp_min=0.3, temp_max=2.5):
        super().__init__()
        self.dropout = float(dropout)
        self.residual, self.sage = backbone == "resgcn", backbone == "sage"
        dims = [in_dim] + [hidden_dim] * depth
        if self.sage:
            self.convs = nn.ModuleList([SAGEConv(dims[i], dims[i + 1]) for i in range(depth)])
        else:
            self.convs = nn.ModuleList([GCNConv(dims[i], dims[i + 1], normalize=False, add_self_loops=False)
                                        for i in range(depth)])
            self.register_buffer("true_degree", true_degree, persistent=False)
            self.register_buffer("deg_inv_sqrt", (true_degree + 1.0).pow(-0.5), persistent=False)
        self._build_readout(hidden_dim, hidden_dim, num_classes, objective, num_temps, temp_min, temp_max)

    def graph(self, edge_index, n_id, num_nodes):
        """The graph arguments every layer receives for this subgraph."""
        if self.sage:
            return (edge_index,)
        return corrected_gcn_graph(edge_index, n_id, num_nodes, self.deg_inv_sqrt, self.true_degree)

    def forward(self, x, edge_index, n_id):
        graph = self.graph(edge_index, n_id, x.size(0))
        h = x
        for index, conv in enumerate(self.convs):
            previous = h
            h = F.relu(conv(F.dropout(h, p=self.dropout, training=self.training), *graph))
            if self.residual and index > 0:
                h = h + previous
        return self.heads(h)


def _single_thread_worker(_worker_id):
    torch.set_num_threads(1)


@torch.no_grad()
def layerwise_inference(model, data, cfg):
    """Exact full-neighbor logits for every node, computed one layer at a time over all nodes."""
    model.eval()
    x_all = data.x
    for index, conv in enumerate(model.convs):
        stage = copy.copy(data)
        stage.x = x_all
        loader = NeighborLoader(stage, input_nodes=None, num_neighbors=[-1], shuffle=False,
                                batch_size=cfg.inference_batch_size, num_workers=cfg.workers,
                                worker_init_fn=_single_thread_worker if cfg.workers > 0 else None)
        outputs = []
        for batch in loader:
            x = batch.x.to(cfg.device, non_blocking=True)
            edge_index = batch.edge_index.to(cfg.device, non_blocking=True)
            n_id = batch.n_id.to(cfg.device, non_blocking=True)
            h = F.relu(conv(x, *model.graph(edge_index, n_id, x.size(0))))[:batch.batch_size]
            if model.residual and index > 0:
                h = h + x[:batch.batch_size]  # x holds every loaded node's previous-layer output
            outputs.append(h.cpu())
        x_all = torch.cat(outputs, dim=0)
    size = cfg.inference_batch_size
    return torch.cat([model.logits(x_all[start:start + size].to(cfg.device), cfg.gamma).cpu()
                      for start in range(0, x_all.size(0), size)], dim=0)


def _sampled_zentropy_loss(out, target, bucket_raw, bucket_id, cfg):
    """Zentropy loss on the seed nodes (the first ``len(target)`` rows) of a sampled subgraph;
    ``bucket_id`` holds the seeds' degree-quantile subgraphs."""
    energy, entropy, q, expected_temperature = out
    bs = target.numel()
    logits = zentropy_logits(energy, entropy, expected_temperature, cfg.gamma)
    bucket_t = bucket_temperatures(bucket_raw, cfg.temp_min, cfg.temp_max)[bucket_id]
    logits_bucket = zentropy_logits(energy[:bs], entropy[:bs], bucket_t, cfg.gamma)
    centered = energy[:bs] - energy[:bs].mean(-1, keepdim=True)
    loss_node = F.cross_entropy(logits[:bs], target)
    loss_bucket = F.cross_entropy(logits_bucket, target)
    anchor = (expected_temperature[:bs] - bucket_t.detach()).square().mean()
    return (loss_node + cfg.bucket_weight * loss_bucket + cfg.distill_weight * anchor
            + cfg.temperature_mi_weight * temperature_mi_loss(q[:bs])
            + cfg.energy_reg_weight * centered.square().mean())


def _train_sampled(cfg, data, split, num_classes):
    fanouts = [int(f) for f in cfg.fanouts.split(",")]
    if len(fanouts) != cfg.depth:
        raise ValueError("fanouts must have one entry per layer")
    z = cfg.objective == "z"
    if z:
        bucket_id = degree_buckets(data.edge_index, data.num_nodes, cfg.num_buckets).to(cfg.device)
    true_degree = None
    if cfg.backbone != "sage":
        true_degree = degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.float32)

    loader = NeighborLoader(data, input_nodes=split["train"], num_neighbors=fanouts, shuffle=True,
                            batch_size=cfg.batch_size, num_workers=cfg.workers,
                            persistent_workers=cfg.workers > 0,
                            worker_init_fn=_single_thread_worker if cfg.workers > 0 else None)
    model = SampledStack(cfg.backbone, data.num_features, cfg.hidden_dim, num_classes, cfg.depth, cfg.dropout,
                         cfg.objective, true_degree, cfg.num_temps, cfg.temp_min, cfg.temp_max).to(cfg.device)
    params = list(model.parameters())
    if z:
        bucket_raw = nn.Parameter(torch.linspace(-1.0, 1.0, cfg.num_buckets, device=cfg.device))
        params.append(bucket_raw)
    optimizer = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    y = data.y.view(-1)

    best_val, best_epoch, best_state = -1.0, 0, copy.deepcopy(model.state_dict())
    epoch = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for batch in loader:
            batch = batch.to(cfg.device)
            optimizer.zero_grad(set_to_none=True)
            out = model(batch.x, batch.edge_index, batch.n_id)
            target = batch.y[:batch.batch_size, 0]
            if z:
                loss = _sampled_zentropy_loss(out, target, bucket_raw, bucket_id[batch.n_id[:batch.batch_size]], cfg)
            else:
                loss = F.cross_entropy(out[:batch.batch_size], target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if z:
                torch.nn.utils.clip_grad_norm_([bucket_raw], cfg.grad_clip)
            optimizer.step()
        if epoch % cfg.eval_every:
            continue
        val = accuracy(layerwise_inference(model, data, cfg).argmax(-1), y, split["valid"])
        if val > best_val:
            best_val, best_epoch, best_state = val, epoch, copy.deepcopy(model.state_dict())
        elif epoch >= cfg.min_epochs and epoch - best_epoch >= cfg.patience:
            break
    model.load_state_dict(best_state)
    test = accuracy(layerwise_inference(model, data, cfg).argmax(-1), y, split["test"])
    return best_val, test, best_epoch, epoch


# ----------------------------------------------------------------------------------------------------
# Full-graph regime: APPNP, SGC
# ----------------------------------------------------------------------------------------------------

def normalized_adjacency(edge_index, num_nodes, device):
    """D^-1/2 (A + I) D^-1/2 as a sparse CSR matrix on ``device``."""
    row, col = edge_index.to(device)
    loop = torch.arange(num_nodes, device=device)
    row, col = torch.cat([row, loop]), torch.cat([col, loop])
    dinv = degree(row, num_nodes).pow(-0.5)  # every degree is >= 1 because of the self-loops
    adj = torch.sparse_coo_tensor(torch.stack([row, col]), dinv[row] * dinv[col], (num_nodes, num_nodes))
    return adj.coalesce().to_sparse_csr()


@torch.no_grad()
def propagate_features(x, adj, depth):
    for _ in range(depth):
        x = torch.sparse.mm(adj, x)
    return x


class FullGraphModel(_Readout):
    """APPNP: an MLP (Linear, ReLU, dropout, Linear) and then ``depth`` personalized-PageRank steps
    h <- (1 - alpha) A h + alpha h0. SGC: no encoder; the readout reads the precomputed A^depth x
    (so CE is a linear classifier), and the temperature network keeps hidden width ``hidden_dim``."""

    def __init__(self, backbone, in_dim, hidden_dim, num_classes, depth, dropout, objective, alpha,
                 num_temps=6, temp_min=0.3, temp_max=2.5):
        super().__init__()
        self.depth, self.alpha = depth, alpha
        self.mlp = None
        if backbone == "appnp":
            self.mlp = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(hidden_dim, hidden_dim))
        readout_dim = in_dim if self.mlp is None else hidden_dim
        self._build_readout(readout_dim, hidden_dim, num_classes, objective, num_temps, temp_min, temp_max)

    def encode(self, x, adj):
        if self.mlp is None:
            return x
        h0 = self.mlp(x)
        h = h0
        for _ in range(self.depth):
            h = (1 - self.alpha) * torch.sparse.mm(adj, h) + self.alpha * h0
        return h

    def forward(self, x, adj):
        return self.heads(self.encode(x, adj))


def _full_graph_zentropy_loss(out, y, train_idx, bucket_raw, bucket_id, edge_index, cfg):
    energy, entropy, q, expected_temperature = out
    logits = zentropy_logits(energy, entropy, expected_temperature, cfg.gamma)
    bucket_t = bucket_temperatures(bucket_raw, cfg.temp_min, cfg.temp_max)[bucket_id]
    logits_bucket = zentropy_logits(energy, entropy, bucket_t, cfg.gamma)
    centered = energy[train_idx] - energy[train_idx].mean(-1, keepdim=True)
    loss_node = F.cross_entropy(logits[train_idx], y[train_idx])
    loss_bucket = F.cross_entropy(logits_bucket[train_idx], y[train_idx])
    anchor = (expected_temperature[train_idx] - bucket_t[train_idx].detach()).square().mean()
    return (loss_node + cfg.bucket_weight * loss_bucket + cfg.distill_weight * anchor
            + cfg.mu * smoothness(expected_temperature, edge_index)
            + cfg.temperature_mi_weight * temperature_mi_loss(q[train_idx])
            + cfg.energy_reg_weight * centered.square().mean())


def _train_full_graph(cfg, data, split, num_classes):
    device = cfg.device
    adj = normalized_adjacency(data.edge_index, data.num_nodes, device)
    x, y = data.x.to(device), data.y.view(-1).to(device)
    split = {name: index.to(device) for name, index in split.items()}
    if cfg.backbone == "sgc":
        x = propagate_features(x, adj, cfg.depth)
    z = cfg.objective == "z"
    if z:
        edge_index = data.edge_index.to(device)
        bucket_id = degree_buckets(edge_index, data.num_nodes, cfg.num_buckets)
    model = FullGraphModel(cfg.backbone, x.size(-1), cfg.hidden_dim, num_classes, cfg.depth, cfg.dropout,
                           cfg.objective, cfg.appnp_alpha, cfg.num_temps, cfg.temp_min, cfg.temp_max).to(device)
    params = list(model.parameters())
    if z:
        bucket_raw = nn.Parameter(torch.linspace(-1.0, 1.0, cfg.num_buckets, device=device))
        params.append(bucket_raw)
    optimizer = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    @torch.no_grad()
    def evaluate():
        model.eval()
        pred = model.logits(model.encode(x, adj), cfg.gamma).argmax(-1)
        return accuracy(pred, y, split["valid"]), accuracy(pred, y, split["test"])

    train_idx = split["train"]
    best_val, best_epoch, best_state = -1.0, 0, copy.deepcopy(model.state_dict())
    epoch = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        out = model(x, adj)
        if z:
            loss = _full_graph_zentropy_loss(out, y, train_idx, bucket_raw, bucket_id, edge_index, cfg)
        else:
            loss = F.cross_entropy(out[train_idx], y[train_idx])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        if z:
            torch.nn.utils.clip_grad_norm_([bucket_raw], cfg.grad_clip)
        optimizer.step()
        if epoch % cfg.eval_every:
            continue
        val, _ = evaluate()
        if val > best_val:
            best_val, best_epoch, best_state = val, epoch, copy.deepcopy(model.state_dict())
        elif epoch >= cfg.min_epochs and epoch - best_epoch >= cfg.patience:
            break
    model.load_state_dict(best_state)
    val, test = evaluate()
    return val, test, best_epoch, epoch


def train(cfg: ProductsConfig) -> Result:
    """Train one model, evaluating every ``eval_every`` epochs and keeping the first epoch that reaches
    the best validation accuracy; stop once ``patience`` epochs pass without improvement (after
    ``min_epochs``)."""
    cfg = resolve(cfg)
    set_seed(cfg.seed)
    torch.set_num_threads(max(1, cfg.cpu_threads))
    data, split, num_classes = load_products(cfg.data_root)
    run = _train_sampled if cfg.backbone in SAMPLED else _train_full_graph
    val, test, best_epoch, epochs_run = run(cfg, data, split, num_classes)
    gc.collect()  # releases the sampler's persistent workers
    return Result(cfg.backbone, cfg.objective, cfg.depth, cfg.seed, val, test, best_epoch, epochs_run)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--objective", choices=("ce", "z"), default="z")
    types = {"int": int, "float": float, "str": str}
    for f in fields(ProductsConfig):
        if f.name in ("backbone", "objective"):
            continue
        kind = str(f.type).split(" | ")[0]
        parser.add_argument("--" + f.name.replace("_", "-"), type=types[kind], default=f.default)
    return parser


def main():
    result = train(ProductsConfig(**vars(make_parser().parse_args())))
    print(json.dumps(asdict(result), sort_keys=True))


if __name__ == "__main__":
    main()
