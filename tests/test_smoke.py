"""Fast CPU checks: every backbone builds and trains for a few epochs under both objectives.

    pytest tests/ -q        (downloads Cora and MUTAG into data/ on first use)
"""

import pytest
import torch

from zgnn.backbones import BACKBONES, EXTRA_BACKBONES, build_backbone
from zgnn.config import FLOAT64_CELLS, LAMBDAS, LAMBDAS_EXTRA, LAMBDAS_ORIGINAL, dataset_defaults
from zgnn.objective import degree_buckets, zentropy_logits
from zgnn.train import OPTIMIZERS, TrainConfig, make_parser, resolve, train


def test_config_covers_every_backbone():
    assert set(LAMBDAS) == set(LAMBDAS_ORIGINAL) == set(BACKBONES)
    assert set(LAMBDAS_EXTRA) == set(EXTRA_BACKBONES)
    assert all(dataset_defaults(ds) for ds, _, _ in FLOAT64_CELLS)


def test_resolve_fills_defaults():
    cfg = resolve(TrainConfig(dataset="Citeseer", backbone="appnp", depth=16))
    assert cfg.precision == "float32" and cfg.hidden_dim == 128
    assert (cfg.distill_weight, cfg.bucket_weight) == (0.25, 0.25)
    assert resolve(TrainConfig(dataset="Citeseer", backbone="resgcn", depth=128)).precision == "float64"


def test_zentropy_logits_reduce_to_entropy_at_zero_energy():
    entropy = torch.randn(5, 3)
    logits = zentropy_logits(torch.zeros(5, 3), entropy, torch.full((5,), 2.0), gamma=0.0)
    assert torch.equal(logits, entropy)


def test_degree_buckets_are_quantiles():
    edge_index = torch.tensor([[0, 1, 2, 3, 0, 0, 1], [1, 2, 3, 0, 2, 3, 3]])
    buckets = degree_buckets(edge_index, 4, 2)
    assert buckets.tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize("backbone", ["resgcn", "gatv2"])
def test_grad_checkpoint_leaves_gradients_unchanged(backbone, monkeypatch):
    net = build_backbone(backbone, 8, 16, depth=3, dropout=0.5)
    x, edge_index = torch.randn(30, 8), torch.randint(0, 30, (2, 90))
    grads = []
    for flag in ("0", "1"):
        monkeypatch.setenv("ZGNN_GRAD_CHECKPOINT", flag)
        net.zero_grad()
        torch.manual_seed(1)
        net(x, edge_index).square().sum().backward()
        grads.append([p.grad.clone() for p in net.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*grads))


@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("objective", ["ce", "z"])
def test_node_training_runs(backbone, objective):
    r = train(TrainConfig(dataset="Cora", backbone=backbone, objective=objective, depth=2, device="cpu",
                          epochs=5, min_epochs=5, eval_every=5))
    assert 0.0 <= r.test_accuracy <= 1.0


@pytest.mark.parametrize("objective", ["ce", "z"])
def test_graph_training_runs(objective):
    from zgnn.graph import GraphConfig, load_graph_dataset, make_folds, train_fold

    graphs, labels, nf, nc = load_graph_dataset("MUTAG", "data/tud")
    cfg = GraphConfig(dataset="MUTAG", backbone="gcn", objective=objective, depth=2, device="cpu",
                      data_root="data/tud", epochs=2, min_epochs=1)
    r = train_fold(cfg, graphs, labels, nf, nc, make_folds(labels))
    assert 0.0 <= r.test_accuracy <= 1.0


def test_optimizer_option():
    assert make_parser().parse_args(["--dataset", "Cora", "--backbone", "gcn", "--optimizer", "adamw"]).optimizer == "adamw"
    assert OPTIMIZERS["adam"] is torch.optim.Adam and OPTIMIZERS["adamw"] is torch.optim.AdamW
    r = train(TrainConfig(dataset="Cora", backbone="gcn", objective="z", depth=2, device="cpu", optimizer="adamw",
                          epochs=5, min_epochs=5, eval_every=5))
    assert 0.0 <= r.test_accuracy <= 1.0


@pytest.mark.parametrize("backbone", EXTRA_BACKBONES)
@pytest.mark.parametrize("objective", ["ce", "z"])
def test_further_encoders_run(backbone, objective):
    r = train(TrainConfig(dataset="Cora", backbone=backbone, objective=objective, depth=2, device="cpu",
                          epochs=5, min_epochs=5, eval_every=5))
    assert 0.0 <= r.test_accuracy <= 1.0


@pytest.mark.parametrize("options", [dict(objective="lin_s"), dict(objective="ce", ce_loss="label_smoothing"),
                                     dict(objective="ce", ce_loss="logit_adjustment"),
                                     dict(objective="ce", ce_loss="focal"), dict(objective="ce", ce_loss_scale=3.0)])
def test_cross_entropy_controls_run(options):
    r = train(TrainConfig(dataset="Cora", backbone="gcn", depth=2, device="cpu", epochs=5, min_epochs=5,
                          eval_every=5, **options))
    assert 0.0 <= r.test_accuracy <= 1.0


def test_synthetic_dials():
    from zgnn.synthetic import generate
    for h in (0.25, 0.7):
        d = generate(1.0, num_nodes=1000, homophily=h)
        src, dst = d.edge_index
        assert abs((d.y[src] == d.y[dst]).float().mean().item() - h) < 0.05
    a, b = generate(0.5, num_nodes=500), generate(0.5, num_nodes=500)
    assert torch.equal(a.edge_index, b.edge_index) and torch.equal(a.x, b.x)


def test_label_regimes_keep_the_test_split():
    from zgnn.data import load_node_dataset
    from zgnn.platonov import long_tail, reduce_labels
    d0, c, _ = load_node_dataset("synthg-h0.25-a1.0", split=0)
    d1 = reduce_labels(d0.clone(), c, "synthg-h0.25-a1.0", 0, label_fraction=0.1, label_noise=0.2)
    assert torch.equal(d1.test_mask, d0.test_mask) and not (d1.train_mask & ~d0.train_mask).any()
    assert torch.equal(d1.y[d0.test_mask], d0.y[d0.test_mask]) and torch.equal(d1.y[d0.val_mask], d0.y[d0.val_mask])
    d2 = long_tail(d0.clone(), c, "synthg-h0.25-a1.0", 0, 10)
    counts = torch.bincount(d2.y[d2.train_mask], minlength=c)
    assert counts.max() / counts.min() == pytest.approx(10, rel=0.15)


@pytest.mark.parametrize("objective", ["ce", "z", "lin_s"])
def test_platonov_protocol_runs(objective):
    from zgnn.platonov import PlatonovConfig, train as train_platonov
    r = train_platonov(PlatonovConfig(dataset="synthg-h0.25-a1.0", model="GAT-sep", objective=objective, device="cpu",
                                      hidden_dim=32, depth=2, steps=3, label_fraction=0.5, imbalance=5,
                                      balanced=True, logit_adjust=True))
    assert 0.0 <= r.test_metric <= 1.0
