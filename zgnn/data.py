"""Node-classification datasets.

Main tables:
  Cora, Citeseer, Pubmed: public Planetoid split, ``split`` is ignored.
  Cornell, Texas, Wisconsin, chameleon, squirrel: the ten geom-gcn splits; ``split`` (modulo 10) selects one.
Further graphs (SI):
  chameleon-filtered, squirrel-filtered: the de-duplicated graphs of Platonov et al. (2023) with their ten splits.
  roman-empire, amazon-ratings, minesweeper, tolokers, questions: the benchmarks of Platonov et al. (2023).
  actor: the geom-gcn Actor graph.
  penn94, genius, arxiv-year: the large non-homophilous graphs of Lim et al. (2021). penn94 ships five splits
    (unlabeled nodes are kept out of every mask), genius and arxiv-year use ten seeded random 50/25/25 splits.
  synthg-h{h}-a{a}: degree-corrected stochastic block models (zgnn/synthetic.py).
Features are row-normalized except on the Platonov et al. and LINKX graphs, which are used as shipped (genius is
standardized per column, since its raw counts overflow wide encoders in float32).
"""

from __future__ import annotations

import os
import urllib.request

import numpy as np
import torch
import torch_geometric.transforms as T
from torch_geometric.data import Data
from torch_geometric.datasets import Actor, HeterophilousGraphDataset, Planetoid, WebKB, WikipediaNetwork
from torch_geometric.utils import remove_self_loops, to_undirected

PLANETOID = ("Cora", "Citeseer", "Pubmed")
WEBKB = ("Cornell", "Texas", "Wisconsin")
WIKIPEDIA = ("chameleon", "squirrel")
NODE_DATASETS = PLANETOID + WEBKB + WIKIPEDIA
FILTERED = ("chameleon-filtered", "squirrel-filtered")
PLATONOV = ("roman-empire", "amazon-ratings", "minesweeper", "tolokers", "questions")
ACTOR = ("actor",)
LINKX = ("penn94", "genius", "arxiv-year")
EXTRA_DATASETS = FILTERED + PLATONOV + ACTOR + LINKX
FILTERED_URL = "https://github.com/yandex-research/heterophilous-graphs/raw/main/data/{}.npz"


def _select_split(data, split):
    split = split % data.train_mask.size(1)
    data.train_mask = data.train_mask[:, split]
    data.val_mask = data.val_mask[:, split]
    data.test_mask = data.test_mask[:, split]
    return data


def _load_filtered(name, root, split):
    stem = name.replace("-", "_")
    path = f"{root}/filtered_wiki/{stem}.npz"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".part{os.getpid()}"
        urllib.request.urlretrieve(FILTERED_URL.format(stem), tmp)
        os.replace(tmp, path)
    raw = np.load(path)
    x = torch.tensor(raw["node_features"], dtype=torch.float)
    y = torch.tensor(raw["node_labels"], dtype=torch.long)
    edge_index = to_undirected(torch.tensor(raw["edges"], dtype=torch.long).t().contiguous(), num_nodes=x.size(0))
    data = T.NormalizeFeatures()(Data(x=x, edge_index=edge_index, y=y))
    split = split % raw["train_masks"].shape[0]
    data.train_mask = torch.tensor(raw["train_masks"][split], dtype=torch.bool)
    data.val_mask = torch.tensor(raw["val_masks"][split], dtype=torch.bool)
    data.test_mask = torch.tensor(raw["test_masks"][split], dtype=torch.bool)
    return data, int(y.max()) + 1, x.size(1)


def _load_arxiv_year(root):
    """ogbn-arxiv with the publication year cut at even quantiles into five classes, as in LINKX."""
    from ogb.nodeproppred import PygNodePropPredDataset
    d = PygNodePropPredDataset(name="ogbn-arxiv", root=f"{root}/ogb", transform=T.ToUndirected())[0]
    years = d.node_year.view(-1).numpy().astype(float)
    label = -np.ones(years.shape[0], dtype=int)
    lower = -np.inf
    for k in range(4):
        upper = np.nanquantile(years, (k + 1) / 5)
        label[(years >= lower) & (years < upper)] = k
        lower = upper
    label[years >= lower] = 4
    return Data(x=d.x, edge_index=d.edge_index, y=torch.tensor(label, dtype=torch.long), num_nodes=d.num_nodes)


def _load_linkx(name, root, split):
    if name == "arxiv-year":
        data = _load_arxiv_year(root)
    else:
        from torch_geometric.datasets import LINKXDataset
        data = LINKXDataset(root=f"{root}/linkx", name=name)[0]
    data.edge_index = to_undirected(remove_self_loops(data.edge_index)[0], num_nodes=data.num_nodes)
    if name == "genius":
        data.x = (data.x - data.x.mean(0)) / data.x.std(0).clamp_min(1e-6)
    labeled = data.y >= 0
    if getattr(data, "train_mask", None) is not None:
        s = split % data.train_mask.size(1)
        data.train_mask = data.train_mask[:, s] & labeled
        data.val_mask = data.val_mask[:, s] & labeled
        data.test_mask = data.test_mask[:, s] & labeled
    else:
        g = torch.Generator().manual_seed(1000 + split)
        idx = torch.nonzero(labeled, as_tuple=True)[0]
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        n_train, n_val = int(0.5 * idx.numel()), int(0.25 * idx.numel())
        for attr, part in (("train_mask", idx[:n_train]), ("val_mask", idx[n_train:n_train + n_val]),
                           ("test_mask", idx[n_train + n_val:])):
            mask = torch.zeros(data.num_nodes, dtype=torch.bool)
            mask[part] = True
            setattr(data, attr, mask)
    data.y = data.y.clamp_min(0)          # unlabeled nodes are in no mask
    return data, int(data.y.max()) + 1, data.x.size(1)


def load_node_dataset(name: str, root: str = "data", split: int = 0):
    """Return ``(data, num_classes, num_features)`` with 1-D train/val/test masks."""
    if name.startswith("synthg-"):
        from .synthetic import load
        data, num_classes, num_features = load(name, root=root)
        return _select_split(data.clone(), split), num_classes, num_features
    if name in FILTERED:
        return _load_filtered(name, root, split)
    if name in LINKX:
        return _load_linkx(name, root, split)
    if name in PLANETOID:
        dataset = Planetoid(root=f"{root}/{name}", name=name, transform=T.NormalizeFeatures())
        return dataset[0], dataset.num_classes, dataset.num_node_features
    if name in WEBKB:
        dataset = WebKB(root=f"{root}/WebKB", name=name, transform=T.NormalizeFeatures())
    elif name in WIKIPEDIA:
        dataset = WikipediaNetwork(root=f"{root}/WikipediaNetwork", name=name,
                                   geom_gcn_preprocess=True, transform=T.NormalizeFeatures())
    elif name in PLATONOV:
        dataset = HeterophilousGraphDataset(root=f"{root}/hetero_platonov", name=name)
    elif name in ACTOR:
        dataset = Actor(root=f"{root}/actor", transform=T.NormalizeFeatures())
    else:
        raise ValueError(f"unknown dataset {name!r}; expected one of {NODE_DATASETS + EXTRA_DATASETS} or synthg-h*-a*")
    return _select_split(dataset[0], split), dataset.num_classes, dataset.num_node_features
