"""Cross-entropy baseline and zentropy (Z-GNN) readouts on top of any backbone."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .backbones import build_backbone


class BaselineClassifier(nn.Module):
    """Backbone + dropout + linear classifier, trained with cross-entropy."""

    def __init__(self, backbone: nn.Module, hidden_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.backbone = backbone
        self.dropout = float(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index):
        h = self.backbone(x, edge_index)
        return self.classifier(F.dropout(h, p=self.dropout, training=self.training))


class TemperatureHead(nn.Module):
    """Amortized temperature network: a two-layer MLP giving a distribution q(T | v) over ``num_temps``
    learnable anchors confined to [temp_min, temp_max]. The last layer starts at zero, so q starts uniform."""

    def __init__(self, input_dim, hidden_dim, num_temps, temp_min, temp_max):
        super().__init__()
        self.temp_min, self.temp_max = float(temp_min), float(temp_max)
        self.raw_temps = nn.Parameter(torch.linspace(-1.0, 1.0, num_temps))
        self.mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_temps))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def temperatures(self):
        return self.temp_min + (self.temp_max - self.temp_min) * torch.sigmoid(self.raw_temps)

    def forward(self, h):
        return torch.softmax(self.mlp(h), dim=-1)


class ZentropyClassifier(nn.Module):
    """Zentropy readout: per-class energy E_c(h_v) and entropy S_c(h_v) heads plus a node-wise
    temperature T_bar(v) = sum_m q_m(v) T_m. Logits are formed by :func:`zgnn.objective.zentropy_logits`.

    ``temperature_features="structure"`` feeds the temperature network the node descriptor phi_v =
    [h_v, standardized log-degree, 1 - cos(h_v, mean of neighbors' h)]; ``"embedding"`` feeds h_v alone.
    """

    def __init__(self, backbone: nn.Module, hidden_dim: int, num_classes: int, dropout: float,
                 num_temps: int = 6, temp_min: float = 0.3, temp_max: float = 2.5,
                 temperature_features: str = "structure", temp_hidden: int | None = None):
        super().__init__()
        if temperature_features not in ("embedding", "structure"):
            raise ValueError("temperature_features must be 'embedding' or 'structure'")
        self.backbone = backbone
        self.dropout = float(dropout)
        self.temperature_features = temperature_features
        self.energy_head = nn.Linear(hidden_dim, num_classes)
        self.entropy_head = nn.Linear(hidden_dim, num_classes)
        extra = 2 if temperature_features == "structure" else 0
        self.temperature_head = TemperatureHead(hidden_dim + extra, temp_hidden or hidden_dim,
                                                num_temps, temp_min, temp_max)
        nn.init.zeros_(self.energy_head.weight)
        nn.init.zeros_(self.energy_head.bias)

    @staticmethod
    def structure_features(h, edge_index):
        src, dst = edge_index
        degree = torch.bincount(dst, minlength=h.size(0)).to(h.dtype).clamp_min(1.0)
        neighbor_sum = torch.zeros_like(h)
        neighbor_sum.index_add_(0, dst, h[src])
        neighbor_mean = neighbor_sum / degree.unsqueeze(-1)
        disagreement = 1.0 - F.cosine_similarity(h, neighbor_mean, dim=-1, eps=1e-8)
        log_degree = torch.log1p(degree)
        log_degree = (log_degree - log_degree.mean()) / (log_degree.std() + 1e-6)
        return torch.stack((log_degree, disagreement), dim=-1)

    def forward(self, x, edge_index):
        """Return ``(energy, entropy, q, temperatures, expected_temperature)``."""
        h = self.backbone(x, edge_index)
        heads_h = F.dropout(h, p=self.dropout, training=self.training)
        energy = self.energy_head(heads_h)
        entropy = self.entropy_head(heads_h)
        temp_h = h
        if self.temperature_features == "structure":
            temp_h = torch.cat((h, self.structure_features(h, edge_index)), dim=-1)
        q = self.temperature_head(temp_h)
        temperatures = self.temperature_head.temperatures()
        return energy, entropy, q, temperatures, q @ temperatures


class StructureLinearClassifier(nn.Module):
    """Cross-entropy control for the structural input of the temperature network: a linear classifier on
    [dropout(h_v), standardized log-degree, 1 - cos(h_v, mean of neighbors' h)]."""

    def __init__(self, backbone: nn.Module, hidden_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.backbone = backbone
        self.dropout = float(dropout)
        self.head = nn.Linear(hidden_dim + 2, num_classes)

    def forward(self, x, edge_index):
        h = self.backbone(x, edge_index)
        s = ZentropyClassifier.structure_features(h, edge_index)
        return self.head(torch.cat((F.dropout(h, p=self.dropout, training=self.training), s), dim=-1))


def build_model(objective: str, backbone: str, in_dim: int, hidden_dim: int, num_classes: int, depth: int,
                dropout: float, heads: int = 1, appnp_alpha: float = 0.1, gcnii_alpha: float = 0.1,
                gcnii_theta: float = 0.5, **zentropy_kwargs) -> nn.Module:
    """``objective`` is ``"ce"`` (cross-entropy baseline), ``"z"`` (zentropy readout) or ``"lin_s"`` (cross-entropy
    with a linear head that also reads the two structural descriptors)."""
    encoder = build_backbone(backbone, in_dim, hidden_dim, depth=depth, dropout=dropout, heads=heads,
                             appnp_alpha=appnp_alpha, gcnii_alpha=gcnii_alpha, gcnii_theta=gcnii_theta)
    if objective in ("ce", "lin_s"):
        model = BaselineClassifier(encoder, hidden_dim, num_classes, dropout)
        if objective == "lin_s":
            # built from the cross-entropy model, so that both share the same encoder initialization per seed
            model = StructureLinearClassifier(model.backbone, hidden_dim, num_classes, dropout)
        return model
    if objective == "z":
        return ZentropyClassifier(encoder, hidden_dim, num_classes, dropout, **zentropy_kwargs)
    raise ValueError("objective must be 'ce', 'z' or 'lin_s'")
