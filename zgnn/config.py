"""Hyperparameters used in the paper.

Dataset-level settings are shared by all seven backbones and by both objectives (the zentropy-only
entries are ignored by cross-entropy). The two adapter coefficients are fixed once per backbone and
used unchanged at every dataset and depth:

    distill_weight = lambda_anchor   (pulls the amortized temperature toward its subgraph temperature)
    bucket_weight  = lambda_sub      (weight of the subgraph-temperature classification branch)
"""

_WEBKB = dict(hidden_dim=64, dropout=0.5, weight_decay=5e-4, gamma=0.01, mu=0.01,
              temperature_mi_weight=0.1, energy_reg_weight=0.5, temperature_features="structure")
_WIKIPEDIA = dict(hidden_dim=128, dropout=0.6, weight_decay=1e-3, gamma=0.01, mu=0.01,
                  temperature_mi_weight=0.05, energy_reg_weight=0.1, temperature_features="structure")

DATASET_DEFAULTS = {
    "Cora": dict(hidden_dim=64, dropout=0.5, weight_decay=5e-4, gamma=0.0, mu=1e-3,
                 temperature_mi_weight=0.1, energy_reg_weight=0.0, temperature_features="embedding"),
    "Citeseer": dict(hidden_dim=128, dropout=0.6, weight_decay=1e-3, gamma=0.01, mu=0.01,
                     temperature_mi_weight=0.1, energy_reg_weight=1.0, temperature_features="structure"),
    "Pubmed": dict(hidden_dim=128, dropout=0.6, weight_decay=1e-3, gamma=0.01, mu=0.01,
                   temperature_mi_weight=0.05, energy_reg_weight=0.1, temperature_features="structure"),
    "Cornell": dict(_WEBKB),
    "Texas": dict(_WEBKB),
    "Wisconsin": dict(_WEBKB),
    "chameleon": dict(_WIKIPEDIA),
    "squirrel": dict(_WIKIPEDIA),
}

# Coefficient pairs used in every experiment: the best validation accuracy pooled over the eight
# node-classification graphs at L=2 and L=16, from the 6 x 4 grid bucket_weight in {0.1, 0.25, 0.5, 1, 2, 4} x
# distill_weight in {0.1, 0.25, 0.5, 1}, after excluding pairs under which any run diverged
# (scripts/calibrate_coefficients.py --grid full --depths 2,16). The APPNP pair was selected with PyG's compounding
# propagation dropout (see backbones.PerStepAPPNP) and is used unchanged with the per-step dropout.
LAMBDAS = {
    "gcn":    dict(distill_weight=0.25, bucket_weight=2.0),
    "resgcn": dict(distill_weight=0.5,  bucket_weight=4.0),
    "gatv2":  dict(distill_weight=0.25, bucket_weight=4.0),
    "sage":   dict(distill_weight=0.25, bucket_weight=4.0),
    "appnp":  dict(distill_weight=0.25, bucket_weight=0.25),
    "sgc":    dict(distill_weight=0.25, bucket_weight=0.1),
    "gcnii":  dict(distill_weight=0.25, bucket_weight=4.0),
}

# Pairs calibrated on a single cell each, listed for comparison in the paper's coefficient table.
LAMBDAS_ORIGINAL = {
    "gcn":    dict(distill_weight=1.0,  bucket_weight=0.1),
    "resgcn": dict(distill_weight=1.0,  bucket_weight=0.1),
    "gatv2":  dict(distill_weight=0.5,  bucket_weight=1.0),
    "sage":   dict(distill_weight=0.25, bucket_weight=0.25),
    "appnp":  dict(distill_weight=0.5,  bucket_weight=4.0),
    "sgc":    dict(distill_weight=0.1,  bucket_weight=2.0),
    "gcnii":  dict(distill_weight=0.25, bucket_weight=0.25),
}

# Graph classification (TU datasets): each backbone uses whichever of its two pairs gives the higher validation
# accuracy pooled over the five TU datasets, which is the original pair for ResGCN, SGC and GCNII.
TU_LAMBDAS = {**LAMBDAS, **{b: LAMBDAS_ORIGINAL[b] for b in ("resgcn", "sgc", "gcnii")}}

# Further graphs of the SI, trained with the same settings as chameleon and squirrel. The synthetic graphs
# (synthg-h*-a*) use the same settings too.
EXTRA_DEFAULTS = {name: dict(_WIKIPEDIA) for name in (
    "chameleon-filtered", "squirrel-filtered", "roman-empire", "amazon-ratings", "minesweeper", "tolokers",
    "questions", "actor", "penn94", "genius", "arxiv-year")}


def dataset_defaults(name: str) -> dict:
    if name in DATASET_DEFAULTS:
        return DATASET_DEFAULTS[name]
    if name in EXTRA_DEFAULTS:
        return EXTRA_DEFAULTS[name]
    if name.startswith("synthg-"):
        return dict(_WIKIPEDIA)
    raise KeyError(f"no default settings for dataset {name!r}")


# Coefficient pairs of the four further encoders of the SI, chosen in the same way (validation accuracy pooled
# over the eight graphs at L=2, from a 3 x 2 grid; scripts/calibrate_coefficients.py).
LAMBDAS_EXTRA = {
    "gin":         dict(distill_weight=1.0,  bucket_weight=0.25),
    "graphconv":   dict(distill_weight=0.25, bucket_weight=0.25),
    "mixhop":      dict(distill_weight=1.0,  bucket_weight=4.0),
    "transformer": dict(distill_weight=0.25, bucket_weight=0.25),
}

# Cells trained in float64 for both objectives and all seeds, because the zentropy loss becomes non-finite in
# float32: ResGCN at L=128, and GIN at L=16 on Pubmed, chameleon and squirrel.
FLOAT64_CELLS = frozenset(
    [(ds, "resgcn", 128) for ds in tuple(DATASET_DEFAULTS) + ("chameleon-filtered", "squirrel-filtered")]
    + [(ds, "gin", 16) for ds in ("Pubmed", "chameleon", "squirrel")])

SEEDS = tuple(range(10))
DEPTHS = (2, 4, 8, 16, 32, 64, 128)
