# From Deformable Sampling to Positional Encoding-Based Spatial Aggregation in Graph Neural Networks

> Graph Neural Networks mainly aggregate information from local neighbours, which limits their
> ability to capture useful non-local dependencies, especially on heterophilous graphs. This work
> starts from a deformable design that learns query offsets in positional-encoding (PE) space,
> shows through diagnostic experiments that the benefit of node-adaptive offsets is unclear, and
> proposes **PEBSAM**: a simpler module that retrieves and aggregates non-local neighbours directly
> in PE space, without learning offsets.

![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Introduction

The repository contains the reference implementation of **PEBSAM** and **PEBSAM-Speed**
([`pebsam.py`](pebsam.py)), the two modules proposed in the paper. The earlier *PEBDSAM* design (learned query offsets in PE space,
Sections 3–4 of the paper) is the motivation and is not part of this release: the diagnostic study
that led to PEBSAM is reported in the paper, and the code here starts from the offset-free module.

Everything needed to reproduce the reported numbers is in one self-contained script: four
backbones (GCN / GAT / GIN / GraphSAGE), four PE types (Katz / Laplacian / ASE / landmark shortest
path), the backbone-only control, the ten official splits, the five seeds, the
seed-1 hyper-parameter search, the neighbourhood diagnostics, and the Actor efficiency benchmark.

## Requirements

- Python 3.12+ (developed under Python 3.12; not tested on older versions)
- PyTorch 2.8.0 (developed under PyTorch 2.8.0; not tested on older versions)
- PyTorch Geometric 2.8.0.post1 (developed under PyTorch Geometric 2.8.0.post1; not tested on older versions)
- Windows / macOS / Linux
- The code automatically uses CUDA if an NVIDIA GPU is available; otherwise, it falls back to CPU.
- See `requirements.txt` for the remaining dependencies.

## Installation

```bash
git clone https://github.com/1113wu/PE-Based-Defense.git
cd PE-Based-Defense

# Create virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# Install PyTorch with CUDA 12.8
pip3 install torch==2.8.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install PyTorch Geometric extension packages first
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.8.0+cu128.html

# Then install torch_geometric
pip install torch_geometric==2.8.0.post1

# Install remaining dependencies
pip install -r requirements.txt
```
> **Note**
> - Python 3.12 or higher is required. (developed under Python 3.12; not tested on older versions)
> - The above commands use venv for environment management. You can also use conda.
> - Do NOT run `pip install -r requirements.txt` alone, as PyTorch and PyG need to be installed separately.

## Run Experiments

All switches live in the configuration block at the top of `pebsam.py`:

```python
DATASET_NAME = "cora"          # actor, cora, citeseer, pubmed, texas, wisconsin,
                               # cornell, chameleon_filtered, squirrel_filtered
PE_TYPE = "katz"               # katz / laplacian / ase / landmark_sp
MODEL_VARIANT = "pebsam"       # none / pebsam / pebsam_speed
GNN_BACKBONE = "gat"           # gat / gcn / gin / graphsage
RUN_TRAINING = True
```

The shipped values are the GAT + PEBSAM configuration on Cora; change the four variables to
reproduce any other cell of the tables (for example `MODEL_VARIANT="pebsam_speed"`, or
`GNN_BACKBONE="gin"`). Then simply:

```bash
python pebsam.py
```

The program downloads the required dataset into `./data` (the two filtered datasets cannot be
downloaded and must be placed manually, see [Datasets](#datasets)), computes (and caches) the
position encoding, builds the fixed KNN graph once, and then runs:

1. Seed-1 grid search over learning rate `{0.001, 0.005, 0.01}` and dropout `{0.3, 0.5, 0.7}`.
   Every combination is evaluated on all ten splits and the one with the highest **mean validation**
   accuracy is selected — the test set is never used for model or hyper-parameter selection.
2. Five seeds × ten official splits with the frozen hyper-parameters; for every seed the test
   accuracy is averaged over the ten splits, and the reported number is the mean ± sample standard
   deviation of those five averages.

Useful switches:

| Switch | Effect |
| --- | --- |
| `RUN_TRAINING = False` | only compute the graph diagnostics / optional efficiency benchmark, no training |
| `RUN_EFFICIENCY_BENCHMARK = True` | time full-graph training steps and inference on Actor (Katz only) |
| `SAVE_TSNE = True` | save a t-SNE plot of the current position encoding |
| `PROTECT_COMPLETED_LEGACY_RESULTS = False` | allow overwriting a finished result directory |
| `FORCE_GEOM_GCN_WEBKB_SPLITS = True` | always use the Geom-GCN NPZ splits for Texas/Wisconsin/Cornell |
| `VERIFY_SPEED_KNN = False` | skip the brute-force check of the rank-window KNN (not recommended) |

## Configuration

Defaults in `main()` of `pebsam.py` (identical for every variant and backbone unless stated):

| Parameter | Default | Description |
|---|---|---|
| `hidden_dim` | 64 | Hidden dimension |
| `pe_dim` | 8 (`pebsam`) / 1 (`pebsam_speed`) / 0 (`none`) | Position-encoding dimension |
| `layer_num` | 2 | Number of layers |
| `k` | 2 | Number of spatial Top-K neighbours |
| `offset_num` | 1 | Number of repeated spatial queries |
| `temperature` | 0.25 | Temperature of the distance-based softmax |
| `weight_decay` | 5e-4 | Weight decay |
| `epochs` / `patience` | 1000 / 100 | Maximum epochs / early-stopping patience |
| `gradient clip` | 0.5 | Maximum gradient norm |
| `LR_SPACE` | `[0.001, 0.005, 0.01]` | Learning-rate grid for the seed-1 search |
| `DROPOUT_SPACE` | `[0.3, 0.5, 0.7]` | Dropout grid for the seed-1 search |
| `SEEDS` | `[12346, 12347, 12348, 12349, 12350]` | Evaluation seeds |

## Datasets

Nine node-classification datasets: three homophilous and six heterophilous. Edge counts include
both directions of every undirected edge; node homophily is averaged over all nodes, with isolated
nodes contributing zero.

| Type | Dataset | Nodes | Edges | Features | Classes | Node homophily (%) | Splits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Homophilous | Cora | 2,708 | 10,556 | 1,433 | 7 | 82.52 | 10 |
| Homophilous | CiteSeer | 3,327 | 9,104 | 3,703 | 6 | 70.62 | 10 |
| Homophilous | PubMed | 19,717 | 88,648 | 500 | 3 | 79.24 | 10 |
| Heterophilous | Actor | 7,600 | 53,318 | 932 | 5 | 21.99 | 10 |
| Heterophilous | Texas | 183 | 558 | 1,703 | 5 | 55.67 | 10 |
| Heterophilous | Wisconsin | 251 | 900 | 1,703 | 5 | 15.52 | 10 |
| Heterophilous | Cornell | 183 | 554 | 1,703 | 5 | 11.10 | 10 |
| Heterophilous | Chameleon-Filtered | 890 | 17,708 | 2,325 | 5 | 24.41 | 10 |
| Heterophilous | Squirrel-Filtered | 2,223 | 93,996 | 2,089 | 5 | 19.05 | 10 |

* Cora, CiteSeer, PubMed, Actor, Texas, Wisconsin and Cornell use the Geom-GCN splits, loaded through
  PyTorch Geometric (WebKB splits are validated, with the official NPZ files as a fallback).
* **Chameleon-Filtered and Squirrel-Filtered** are provided by Platonov et al. (ICLR 2023). Download the
  undirected versions (`chameleon_filtered.npz` and `squirrel_filtered.npz`) from the official repository
  [yandex-research/heterophilous-graphs](https://github.com/yandex-research/heterophilous-graphs/tree/main/data)
  and place both files in the `yandex_heterophilous_data/` directory, alongside the training script.
  Do not use the files with the `_directed.npz` suffix.
  Our code uses the ten predefined train/validation/test splits provided with these datasets. It removes
  self-loops and converts the graphs to undirected graphs, consistent with the preprocessing described
  in the paper.
  The dataset files are not redistributed in this repository.
* All models use the same splits. Self-loops are removed and every graph is made undirected before
  any positional encoding is computed; node features are used without additional normalisation.

Datasets are cached under `./data` and are **not** committed.

## Outputs

Results are written next to the script, one directory per configuration
(`pebsam_hpo_5seeds_<dataset>/`, with `pebsam_speed/pe_<type>/`,
`backbone_comparisons/<backbone>/<variant>/pe_<type>/` or `backbone_baselines/<backbone>/`
for the non-default variants):

```text
pebsam_hpo_5seeds_<dataset>/
├── seed1_hpo.csv               # seed-1 grid search, validation only
├── all_50_results.csv          # 5 seeds × 10 splits test accuracy
├── per_seed_summary.csv
├── final_summary.json          # selected hyper-parameters, mean ± std, input fingerprints
├── graph_diagnostics.json      # KNN label homophily, overlap ratio, node homophily
├── katz_pe_<hash>.npy          # PE cache, shared by all seeds
├── efficiency_actor.json       # only for Actor with RUN_EFFICIENCY_BENCHMARK = True
└── efficiency_actor_table.csv
```

## Method Overview

| Variant | Position encoding | Spatial KNN | Notes |
| --- | --- | --- | --- |
| `pebsam` | 8-D multi-scale Katz | chunked exact all-pairs | `O(N²d)` distance work, chunked memory |
| `pebsam_speed` | 1-D Katz (largest diffusion scale of the 8-D PE) | deterministic rank-window, exact | `O(N log N + NK log K)` time, `O(NK)` extra memory; neighbour distances verified against brute force on sampled nodes |
| `none` | — | — | backbone-only control inside the *same* PEBSAM scaffold: identical input projection, two 64-dim layers, residual + ELU, dropout, classifier, but no PE, no KNN and no gate |

The position encodings are computed once from the graph alone (labels never take part), cached by an
edge-order-invariant graph fingerprint with a format version tag, and reused bit-identically by every
seed and split. The spatial branch aggregates neighbour features with feature attention and
aggregates neighbour PEs with distance-based weights; FiLM uses the aggregated PE to modulate the
spatial features; an adaptive gate fuses the structural and spatial representations, followed by a
residual connection and ELU.

## What Changed in This Release

The single-file `pebsam.py` is not a cosmetic merge of the old modules: the positional-encoding
computation and the evaluation protocol were rewritten.

| Area | Original modular release (`legacy/`) | Current `pebsam.py` |
| --- | --- | --- |
| Katz PE | `Katz_PE.py`: adjacency taken as given (no self-loop removal / symmetrisation, no dedup or binarisation), `eigs` without a fixed start vector, one `linspace(0.1, 0.9)·α_max` scale grid — for `pe_dim = 1` this yields the weakest scale `0.1·α_max` | removes self-loops, forces undirected, `sum_duplicates()` + binarises + sorts, `eigsh(..., v0=ones)` for a deterministic `λ_max`, and `pe_dim = 1` uses `0.9·α_max` (same scale as the last column of the 8-D PE) |
| Katz caching | recomputed on every run | disk cache keyed by an edge-order-invariant graph fingerprint (`katz-v3-speed-d1-alpha90`), so all seeds and reruns share one bit-identical PE; SHA-256 printed |
| Laplacian PE | PyG `AddLaplacianEigenvectorPE` on the whole graph (returns mostly null modes when the graph has many components, e.g. Actor) | per-connected-component eigendecomposition, null modes dropped per component, positive modes globally sorted, sign-canonicalised, standardised |
| Other encodings | Katz, Laplacian | adds ASE and landmark shortest path (`ase`, `landmark_sp`) on the same undirected binary adjacency |
| Speed KNN | `top_1d_sorted.py` inside the layer, at every forward pass, candidates include the node itself | precomputed once: deterministic rank-window over the 1-D PE, `2K` candidates excluding self, verified against brute force on sampled nodes |
| Protocol | fixed `lr`, `dropout`; 10 runs with different seeds on one split | 10 official splits × 5 seeds; seed-1 grid search on **validation** only; cosine schedule; best-validation checkpoint restored before the single test evaluation |
| Backbones | separate `标准*.py` scripts | `GAT/GCN/GIN/GraphSAGE` switchable in the same pipeline, plus the `none` control |
| Defaults | `offset_num = 8`, `temperature = 0.5` | `offset_num = 1`, `temperature = 0.25` |
| Diagnostics | — | KNN label homophily, overlap ratio, node homophily, optional t-SNE, Actor efficiency benchmark |

If you need the numerical behaviour of the original release, use [`legacy/`](legacy); its files are
kept byte-identical to the first upload.

## Legacy Modular Release

```text
legacy/
├── Katz_PE_GAT+.py                  # main program, GAT backbone with Katz PE
├── Lap_PE_GAT+.py                   # main program, GAT backbone with Laplacian PE
├── PEBSAM.py / PEBSAM_Speed.py      # layer implementations (M repeated PE queries)
├── Film.py / GAT_Style_agg.py / differentiable_topk.py / top_1d_sorted.py
├── Katz_PE.py / load_geom_gcn_splits.py
├── 标准GAT.py / 标准GCN.py / 标准GIN.py / 标准GraphSAGE.py   # standalone backbone scripts from the first release
└── Katz_Compute metrics and visualization.py / Lap_Compute metrics and visualization.py
```

Run them with, for example, `python legacy/Katz_PE_GAT+.py`. They keep the older defaults
(`offset_num`, `temperature`) and write their own `data/` and result folders.

## Notes

- The dataset is downloaded on the first run, which requires an internet connection.
- Katz positional encoding solves sparse linear systems and can be slow for large graphs; the result is cached under the result directory.
- `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"` is set at the start of the code to resolve OpenMP library conflicts on Windows; it is harmless elsewhere.
- If no GPU is available, the program falls back to the CPU, though training is significantly slower.

## Paper

*From Deformable Sampling to Positional Encoding-Based Spatial Aggregation in Graph Neural Networks*

- Jinhua Wu, Xinliang Zhang (Henan Polytechnic University)
- arXiv: [https://arxiv.org/abs/2609.13712](https://arxiv.org/abs/2609.13712)
- DOI: [paper link](https://doi.org/xx.xxxx/xxx)

## Contributing

- Issues and pull requests are welcome.
- If you find any bugs or have suggestions for improvement, feel free to open an issue.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Author

- Jinhua Wu — GitHub: [@1113wu](https://github.com/1113wu) — 212507010028@home.hpu.edu.cn
- Xinliang Zhang — Henan Polytechnic University

## Citation

If you find our work useful in your research, please cite our paper:

```bibtex
@article{wu2026deformablesampling,
      title={From Deformable Sampling to Positional Encoding-Based Spatial Aggregation in Graph Neural Networks},
      author={Wu, Jinhua and Zhang, Xinliang},
      year={2026},
      eprint={2609.13712},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2609.13712}
}
```
