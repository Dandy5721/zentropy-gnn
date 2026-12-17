"""Train one node-classification model with cross-entropy (``ce``) or zentropy (``z``).

Both objectives share the encoder, the dataset hyperparameters, the split, the optimizer and the
early-stopping rule, so a (dataset, backbone, depth, seed) cell is a paired comparison.

    python -m zgnn.train --dataset Citeseer --backbone appnp --depth 16 --objective z --device cuda:0
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
import torch.nn.functional as F

from .backbones import BACKBONES, EXTRA_BACKBONES
from .config import FLOAT64_CELLS, LAMBDAS, LAMBDAS_EXTRA, dataset_defaults
from .data import load_node_dataset
from .models import build_model
from .objective import (bucket_temperatures, degree_buckets, smoothness, temperature_mi_loss,
                        zentropy_logits)


@dataclass
class TrainConfig:
    dataset: str
    backbone: str
    objective: str = "z"                 # "ce", "z", or "lin_s" (cross-entropy, linear head on [h_v, s_v])
    depth: int = 2
    seed: int = 0                        # also selects the split on the heterophilic graphs
    device: str = "cuda"
    data_root: str = "data"
    precision: str = "auto"              # "float32", "float64", or "auto" (float64 on FLOAT64_CELLS)
    epochs: int = 600
    min_epochs: int = 100
    patience: int = 80
    eval_every: int = 5
    lr: float = 0.01
    optimizer: str = "adam"              # "adam" (L2 weight decay; main tables) or "adamw" (decoupled weight decay)
    ce_loss: str = "ce"                  # cross-entropy runs: "ce", "label_smoothing", "logit_adjustment", "focal"
    ce_loss_scale: float = 1.0           # cross-entropy runs: multiply the loss by this factor
    grad_clip: float = 5.0
    heads: int = 1
    appnp_alpha: float = 0.1
    gcnii_alpha: float = 0.1
    gcnii_theta: float = 0.5
    num_temps: int = 6
    temp_min: float = 0.3
    temp_max: float = 2.5
    temp_hidden: int | None = None       # width of the temperature network; None = hidden_dim
    num_buckets: int = 6                 # K, number of degree-quantile subgraphs
    # None = use the dataset default (config.DATASET_DEFAULTS) / backbone default (config.LAMBDAS)
    hidden_dim: int | None = None
    dropout: float | None = None
    weight_decay: float | None = None
    gamma: float | None = None
    mu: float | None = None
    temperature_mi_weight: float | None = None
    energy_reg_weight: float | None = None
    temperature_features: str | None = None
    distill_weight: float | None = None  # lambda_anchor; None = config.LAMBDAS
    bucket_weight: float | None = None   # lambda_sub


@dataclass
class Result:
    dataset: str
    backbone: str
    objective: str
    depth: int
    seed: int
    precision: str
    val_accuracy: float
    test_accuracy: float
    val_loss: float
    best_epoch: int
    epochs_run: int
    mean_temperature: float | None
    std_temperature: float | None


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve(cfg: TrainConfig) -> TrainConfig:
    """Fill every ``None`` field from the dataset and backbone defaults."""
    cfg = copy.copy(cfg)
    for name, value in dataset_defaults(cfg.dataset).items():
        if getattr(cfg, name) is None:
            setattr(cfg, name, value)
    for name, value in {**LAMBDAS, **LAMBDAS_EXTRA}[cfg.backbone].items():
        if getattr(cfg, name) is None:
            setattr(cfg, name, value)
    if cfg.precision == "auto":
        cfg.precision = "float64" if (cfg.dataset, cfg.backbone, cfg.depth) in FLOAT64_CELLS else "float32"
    return cfg


class _Zentropy:
    """Zentropy training state: the model plus K free subgraph temperatures (one per degree bucket).

    Training optimizes, on the training nodes,
        CE(zentropy logits at the amortized T_bar(v))
        + bucket_weight  * CE(zentropy logits at the subgraph temperature T_r(v))
        + distill_weight * mean (T_bar(v) - stopgrad T_r(v))^2
        + mu * temperature smoothness over edges + temperature_mi_weight * MI regularizer
        + energy_reg_weight * mean squared class-centered energy.
    Predictions at validation and test time use only the amortized branch T_bar(v).
    """

    def __init__(self, model, data, cfg):
        self.model, self.cfg = model, cfg
        self.bucket_id = degree_buckets(data.edge_index, data.x.size(0), cfg.num_buckets)
        self.bucket_raw = torch.nn.Parameter(torch.linspace(-1.0, 1.0, cfg.num_buckets, device=cfg.device))

    def parameters(self):
        return list(self.model.parameters()) + [self.bucket_raw]

    def forward(self, data):
        energy, entropy, q, _, expected_temperature = self.model(data.x, data.edge_index)
        logits = zentropy_logits(energy, entropy, expected_temperature, self.cfg.gamma)
        return logits, energy, entropy, q, expected_temperature

    def loss(self, data):
        cfg = self.cfg
        logits, energy, entropy, q, expected_temperature = self.forward(data)
        bucket_t = bucket_temperatures(self.bucket_raw, cfg.temp_min, cfg.temp_max)[self.bucket_id]
        logits_bucket = zentropy_logits(energy, entropy, bucket_t, cfg.gamma)
        mask, y = data.train_mask, data.y[data.train_mask]
        centered = energy[mask] - energy[mask].mean(-1, keepdim=True)
        loss_node = F.cross_entropy(logits[mask], y)
        loss_bucket = F.cross_entropy(logits_bucket[mask], y)
        anchor = (expected_temperature[mask] - bucket_t[mask].detach()).square().mean()
        return (
            loss_node
            + cfg.bucket_weight * loss_bucket
            + cfg.distill_weight * anchor
            + cfg.mu * smoothness(expected_temperature, data.edge_index)
            + cfg.temperature_mi_weight * temperature_mi_loss(q)
            + cfg.energy_reg_weight * centered.square().mean()
        )

    def clip(self, max_norm):
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)
        torch.nn.utils.clip_grad_norm_([self.bucket_raw], max_norm)

    def val_loss(self, logits, target):
        return F.cross_entropy(logits, target)

    def predict(self, data):
        logits, _, _, _, expected_temperature = self.forward(data)
        return logits, expected_temperature

    def state(self):
        return _snapshot(self.model), self.bucket_raw.detach().clone()

    def load(self, state):
        self.model.load_state_dict(state[0])
        self.bucket_raw.data.copy_(state[1])


def _cross_entropy_variant(name, scale):
    """The loss of a cross-entropy run, used for training and for the validation loss that breaks ties."""
    def loss(logits, target):
        if name == "label_smoothing":
            value = F.cross_entropy(logits, target, label_smoothing=0.1)
        elif name == "logit_adjustment":             # Menon et al. (2021): add the log class prior of the targets
            prior = torch.bincount(target, minlength=logits.size(-1)).to(logits.dtype) / target.numel()
            value = F.cross_entropy(logits + torch.log(prior.clamp_min(1e-12)), target)
        elif name == "focal":                        # Lin et al. (2017), focusing parameter 2
            logp = F.log_softmax(logits, dim=-1).gather(-1, target.view(-1, 1)).squeeze(-1)
            value = (-(1 - logp.exp()) ** 2 * logp).mean()
        elif name == "ce":
            value = F.cross_entropy(logits, target)
        else:
            raise ValueError(f"unknown ce_loss {name!r}")
        return scale * value if scale != 1.0 else value
    return loss


class _CrossEntropy:
    def __init__(self, model, data, cfg):
        self.model, self.cfg = model, cfg
        self.criterion = _cross_entropy_variant(cfg.ce_loss, cfg.ce_loss_scale)

    def parameters(self):
        return self.model.parameters()

    def loss(self, data):
        logits = self.model(data.x, data.edge_index)
        return self.criterion(logits[data.train_mask], data.y[data.train_mask])

    def val_loss(self, logits, target):
        return self.criterion(logits, target)

    def clip(self, max_norm):
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)

    def predict(self, data):
        return self.model(data.x, data.edge_index), None

    def state(self):
        return _snapshot(self.model)

    def load(self, state):
        self.model.load_state_dict(state)


def _snapshot(model):
    """State-dict copy for restoring the best epoch."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}


@torch.no_grad()
def _evaluate(runner, data):
    runner.model.eval()
    logits, temperature = runner.predict(data)
    val_loss = runner.val_loss(logits[data.val_mask], data.y[data.val_mask]).item()
    val_acc = (logits[data.val_mask].argmax(-1) == data.y[data.val_mask]).float().mean().item()
    test_acc = (logits[data.test_mask].argmax(-1) == data.y[data.test_mask]).float().mean().item()
    temp = (None, None) if temperature is None else (temperature.mean().item(), temperature.std().item())
    return val_loss, val_acc, test_acc, temp


def train(cfg: TrainConfig, return_model: bool = False):
    """Train one model; select the epoch with the best validation accuracy (ties: lower validation loss)."""
    cfg = resolve(cfg)
    set_seed(cfg.seed)
    data, num_classes, in_dim = load_node_dataset(cfg.dataset, root=cfg.data_root, split=cfg.seed)
    if cfg.precision == "float64":
        data = data.apply(lambda t: t.double() if t.is_floating_point() else t)
    data = data.to(cfg.device)

    zkw = {}
    if cfg.objective == "z":
        zkw = dict(num_temps=cfg.num_temps, temp_min=cfg.temp_min, temp_max=cfg.temp_max,
                   temperature_features=cfg.temperature_features, temp_hidden=cfg.temp_hidden)
    model = build_model(cfg.objective, cfg.backbone, in_dim, cfg.hidden_dim, num_classes, cfg.depth,
                        cfg.dropout, heads=cfg.heads, appnp_alpha=cfg.appnp_alpha,
                        gcnii_alpha=cfg.gcnii_alpha, gcnii_theta=cfg.gcnii_theta, **zkw)
    if cfg.precision == "float64":
        model = model.double()
    model = model.to(cfg.device)
    runner = (_Zentropy if cfg.objective == "z" else _CrossEntropy)(model, data, cfg)
    optimizer = OPTIMIZERS[cfg.optimizer](runner.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_acc, best_loss, best_epoch = -1.0, float("inf"), 0
    best_state = runner.state()
    epoch = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = runner.loss(data)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
        loss.backward()
        if cfg.grad_clip > 0:
            runner.clip(cfg.grad_clip)
        optimizer.step()
        if epoch % cfg.eval_every != 0 and epoch != cfg.epochs:
            continue
        val_loss, val_acc, _, _ = _evaluate(runner, data)
        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
            best_state = runner.state()
        elif epoch >= cfg.min_epochs and epoch - best_epoch >= cfg.patience:
            break
    runner.load(best_state)
    val_loss, val_acc, test_acc, (temp_mean, temp_std) = _evaluate(runner, data)
    result = Result(cfg.dataset, cfg.backbone, cfg.objective, cfg.depth, cfg.seed, cfg.precision,
                    val_acc, test_acc, val_loss, best_epoch, epoch, temp_mean, temp_std)
    if return_model:
        return result, model, data
    return result


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="a dataset of zgnn/data.py")
    parser.add_argument("--backbone", choices=BACKBONES + EXTRA_BACKBONES, required=True)
    parser.add_argument("--objective", choices=("ce", "z", "lin_s"), default="z")
    parser.add_argument("--ce-loss", choices=("ce", "label_smoothing", "logit_adjustment", "focal"), default="ce")
    parser.add_argument("--precision", choices=("auto", "float32", "float64"), default="auto")
    parser.add_argument("--optimizer", choices=tuple(OPTIMIZERS), default="adam",
                        help="adam: L2 weight decay (main tables); adamw: decoupled weight decay")
    types = {"int": int, "float": float, "str": str}
    for f in fields(TrainConfig):
        if f.name in ("dataset", "backbone", "objective", "precision", "optimizer", "ce_loss"):
            continue
        kind = str(f.type).split(" | ")[0]
        parser.add_argument("--" + f.name.replace("_", "-"), type=types[kind], default=f.default)
    return parser


def main():
    result = train(TrainConfig(**vars(make_parser().parse_args())))
    print(json.dumps(asdict(result), sort_keys=True))


if __name__ == "__main__":
    main()
