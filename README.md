# Z-GNN: zentropy readouts for graph neural networks

Code for *Turbocharging Graph Neural Networks with Zentropy*.

Z-GNN replaces the softmax/cross-entropy readout of a GNN with a zentropy readout. Each class $c$ has an
energy $E_c(v)$ and an intrinsic entropy $S_c(v)$, each node $v$ has a temperature $T(v)$, and

$$
p_c(v) = \frac{1}{Z(v)} \exp\left(-\frac{E_c(v)}{T(v)} + S_c(v) - \frac{S_c(v)^2}{\gamma^2}\right),
$$

where $Z(v)$ normalizes over the classes ($k_B = 1$).

The encoder is unchanged. Cross-entropy and zentropy share the encoder, hyperparameters, splits and early
stopping, so every (dataset, backbone, depth, seed) cell is a paired comparison. On ogbn-products, the neighbor
samples drawn for a seed differ between the two objectives (see `zgnn/products.py`).

## Install

```bash
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
pip install -r requirements.txt   # includes pytest
pytest tests/ -q          # CPU smoke tests
```

Datasets download into `data/` on first use.

## Run

```bash
# one run; prints a JSON line with validation and test accuracy (--objective ce: the cross-entropy baseline)
python -m zgnn.train --dataset Citeseer --backbone appnp --depth 16 --objective z --device cuda:0
```

Full grids of the paper (each runner appends one CSV row per run, skips finished runs, and takes `--shard i/n`
to split the work over GPUs):

| Experiment | Command |
|---|---|
| Node classification (8 graphs x 7 backbones x 7 depths x 10 seeds) | `python scripts/run_node_classification.py` |
| ogbn-arxiv, ogbn-mag | `python scripts/run_ogb.py --dataset arxiv` (or `mag`) |
| ogbn-products | `python scripts/run_ogbn_products.py` |
| Graph classification (5 TUDatasets, 10-fold CV) | `python scripts/run_graph_classification.py` |
| Node classification with decoupled weight decay (AdamW) | `python scripts/run_node_classification.py --optimizer adamw --depths 2,4,8,16 --out results/adamw/node_classification.csv` |

Supplementary experiments (SI):

| Experiment | Command |
|---|---|
| Baselines of Platonov et al. (2023) on their five benchmarks | `python scripts/run_platonov.py --objectives ce,z,lin_s` |
| Coefficient grid under that protocol | `python scripts/run_platonov.py --objectives z --grid --out results/platonov/grid.csv` |
| Large non-homophilous graphs (penn94, arxiv-year, genius) | `python scripts/run_platonov.py --datasets penn94,arxiv-year,genius --models GCN,SAGE,GAT-sep,GT-sep --pairs inherited --out results/platonov/large.csv` |
| Label scarcity, label noise, long-tailed labels | `python scripts/run_platonov.py --label-fractions ...`, `--label-noise ...`, `--imbalance 10,50 --balanced --logit-adjust both` (see `--help`) |
| Synthetic graphs with a homophily dial and a degree-label dial | `python scripts/run_synthetic.py` |
| Sensitivity to the settings of Z-GNN, loss-level alternatives to cross-entropy | `python scripts/run_sensitivity.py` |
| Four further encoders (GIN, GraphConv, MixHop, TransformerConv) | `python scripts/run_node_classification.py --backbones gin,graphconv,mixhop,transformer --depths 2,4,8,16` |
| Coefficient pair of an encoder, chosen on validation | `python scripts/calibrate_coefficients.py --backbones gin` |
| Calibration (ECE, NLL) before and after temperature scaling | `python scripts/run_calibration.py` |

`python scripts/summarize.py results/<name>*.csv --out results/summary/<name>.csv` reports, per cell, the mean and std of two arms (`--pair z,ce` by
default), their mean paired difference and the two-sided exact sign-flip p-value.

## Configuration

Node-classification settings are in `zgnn/config.py`; the large-graph and graph-classification settings are
the defaults at the top of `zgnn/ogb.py`, `zgnn/products.py` and `zgnn/graph.py`. `python -m zgnn.train`
and `python -m zgnn.products` accept any setting on the command line (`--help`). Each backbone has one
coefficient pair, `config.LAMBDAS` (`config.LAMBDAS_EXTRA` for the four further encoders), used unchanged in every
node-classification experiment; on graph classification, ResGCN, SGC and GCNII use their original pair, which has
the higher TU validation accuracy (`config.TU_LAMBDAS`). The optimizer is Adam with L2 weight decay (`--optimizer adam`, the default, as in the main tables);
`--optimizer adamw` uses decoupled weight decay.

| Paper | Code |
|---|---|
| $\lambda_{\mathrm{sub}}$, $\lambda_{\mathrm{anchor}}$ | `bucket_weight`, `distill_weight` |
| $1/\gamma^2$ | `gamma` |
| $\mu$, $\lambda_{\mathrm{MI}}$, $\lambda_E$ | `mu`, `temperature_mi_weight`, `energy_reg_weight` |
| $K$ subgraphs, $M$ anchors, $[T_{\min}, T_{\max}]$ | `num_buckets`, `num_temps`, `temp_min`, `temp_max` |
