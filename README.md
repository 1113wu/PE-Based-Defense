# From deformable sampling to positional encoding-based spatial aggregation in graph neural networks

> Graph Neural Networks mainly aggregate information from local neighbours, which limits their
> ability to capture useful non-local dependencies, especially on heterophilous graphs. This work
> starts from a deformable design that learns query offsets in positional-encoding (PE) space,
> shows through diagnostic experiments that the benefit of node-adaptive offsets is unclear, and
> proposes **PEBSAM**: a simpler module that retrieves and aggregates non-local neighbours directly
> in PE space, without learning offsets.

![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-red)
![License](https://img.shields.io/badge/License-MIT-green)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22765920.svg)](https://doi.org/10.5281/zenodo.22765920)

## Introduction

The repository contains the reference implementation of **PEBSAM** and **PEBSAM-Speed**
([`pebsam.py`](pebsam.py)), the two modules proposed in the paper. The earlier *PEBDSAM* design (learned query offsets in PE space,
Sections 3–4 of the paper) is the motivation and is not part of this release: the diagnostic study
that led to PEBSAM is reported in the paper, and the code here starts from the offset-free module.

Everything needed to reproduce the reported numbers is in one self-contained script: four
backbones (GCN / GAT / GIN / GraphSAGE), four PE types (Katz / Laplacian / ASE / landmark shortest
path), the backbone-only control, the ten official splits, the five seeds, a seed-1 joint search over
learning rate, dropout and K, the neighbourhood diagnostics, and the Actor efficiency benchmark.
The ablation experiments of the development scripts (K sensitivity, PE replacement, component
removal, random-neighbour retrieval) are **not** included in this release.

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
DATASETS = []                  # non-empty: run these datasets instead,
                               # e.g. ["actor", "cora", "citeseer"]
PE_TYPE = "katz"               # katz / laplacian / ase / landmark_sp
MODEL_VARIANT = "pebsam"       # none / pebsam / pebsam_speed
GNN_BACKBONE = "gat"           # gat / gcn / gin / graphsage
RUN_TRAINING = True
```

The shipped values are the GAT + PEBSAM configuration on Cora; change these variables to
reproduce any other cell of the tables (for example `MODEL_VARIANT="pebsam_speed"`, or
`GNN_BACKBONE="gin"`). Then simply:

```bash
python pebsam.py
```

The program downloads the required dataset into `./data` (the two filtered datasets cannot be
downloaded and must be placed manually, see [Datasets](#datasets)), computes (and caches) the
position encoding, builds the KNN graph once for all K, and then runs:

1. **Seed-1 joint search** over learning rate `{0.001, 0.005, 0.01, 0.02, 0.05}`, dropout
   `{0.1, 0.3, 0.5, 0.7}` and `K ∈ {2, 4, 8, 12, 16}` — 100 candidates for PEBSAM/PEBSAM-Speed
   (20 for `none`, which has no K). Every candidate is evaluated on all ten splits with seed 1 and
   the candidate with the highest **mean validation accuracy** is frozen; the test set is never used
   for model or hyper-parameter selection, and ties are broken by grid order.
2. **Five seeds × ten official splits** with the frozen configuration; for every seed the test
   accuracy is averaged over the ten splits, and the reported number is the mean ± sample standard
   deviation of those five averages.

Training uses Adam, a cosine schedule to `min(1e-4, lr·0.1)`, gradient clipping at 0.5 and
**strict early stopping**: only a validation accuracy strictly better than the best so far resets
the patience counter (a tie counts against it), and the first best-validation checkpoint is restored
before the single test evaluation.

Useful switches:

| Switch | Effect |
| --- | --- |
| `HPO_ENABLED = False` | reuse the frozen configuration already stored in the run directory |
| `HPO_RUN_FINAL_FIVE_SEEDS = False` | run the search only, skip the 5-seed test evaluation |
| `HPO_RESUME = True` | reuse cached per-split results (content-addressed JSON) |
| `RUN_TRAINING = False` | skip training; only build PE/KNN and write the diagnostics |
| `RUN_EFFICIENCY_BENCHMARK = True` | time full-graph training steps and inference on Actor (GAT + Katz only) |
| `SAVE_TSNE = True` | save a t-SNE plot of the current position encoding |
| `SAVE_GRAPH_DIAGNOSTICS = False` | skip the homophily / overlap diagnostics |
| `FORCE_GEOM_GCN_WEBKB_SPLITS = True` | always use the Geom-GCN NPZ splits for Texas/Wisconsin/Cornell |
| `VERIFY_SPEED_KNN = False` | skip the brute-force check of the 1-D rank-window KNN |

## Configuration

Defaults in the configuration block of `pebsam.py` (identical for every variant and backbone
unless stated):

| Parameter | Default | Description |
|---|---|---|
| `hidden_dim` | 64 | Hidden dimension |
| `pe_dim` | 8 (`pebsam`) / 1 (`pebsam_speed`) / 0 (`none`) | Position-encoding dimension |
| `layer_num` | 2 | Number of layers |
| `k` | searched in `[2, 4, 8, 12, 16]` | Number of spatial Top-K neighbours (joint with lr/dropout) |
| `offset_num` | 1 | Number of repeated spatial queries |
| `temperature` | 0.25 | Temperature of the distance-based softmax |
| `weight_decay` | 5e-4 | Weight decay |
| `epochs` / `patience` | 1000 / 100 | Maximum epochs / early-stopping patience (strict improvement) |
| gradient clip | 0.5 | Maximum gradient norm |
| optimizer / schedule | Adam / cosine | `eta_min = min(1e-4, lr·0.1)`, `T_max = epochs` |
| `LR_SPACE` | `[0.001, 0.005, 0.01, 0.02, 0.05]` | Learning-rate grid for the seed-1 search |
| `DROPOUT_SPACE` | `[0.1, 0.3, 0.5, 0.7]` | Dropout grid for the seed-1 search |
| `K_SPACE` | `[2, 4, 8, 12, 16]` | K grid for the seed-1 search (`none` skips it) |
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

Each configuration writes to its own run directory under `OUTPUT_FOLDER`
(`backbone_speed_aligned_fixed025_v2_strict/` by default):

```text
backbone_speed_aligned_fixed025_v2_strict/<dataset>/<backbone>/<variant>/pe_<type>/run_<hash>/
├── protocol.json               # protocol, code/graph/PE fingerprints, library versions, device
├── validation_splits/          # per-(config, seed, split) validation cache
├── formal_splits/              # per-(config, seed, split) test cache
├── hpo_summary.csv             # mean validation accuracy per candidate
├── hpo_splits.csv              # per-split validation detail
├── selected_configs.json       # frozen joint-best (lr, dropout, K)
├── all_50_results.csv          # 5 seeds × 10 splits test accuracy
├── per_seed_summary.csv
├── full_summary.csv
├── final_summary.json          # selected config, mean ± std, parameter count, fingerprints
├── graph_diagnostics.json      # KNN label homophily, overlap ratio, node homophily
└── efficiency/…                # only for Actor with RUN_EFFICIENCY_BENCHMARK = True
```

The `<hash>` in `run_<hash>` is derived from the protocol, so changing any protocol field creates a
new directory instead of overwriting old results. Position encodings live one level higher, in
`OUTPUT_FOLDER/<dataset>/pe_cache/<hash>/`, and are shared by every backbone/variant of that dataset.
Per-split results are cached as content-addressed JSON; with `HPO_RESUME = True` a rerun continues
from the cache, and deleting the run directory forces a clean recomputation.

## Method Overview

| Variant | Position encoding | Spatial KNN | Notes |
| --- | --- | --- | --- |
| `pebsam` | 8-D multi-scale Katz | FP64 exact top-K, chunked (`B = 128`), node-ID tie-break | `O(N²d)` distance work; the ranking is computed once for `max(K)` so every K uses a nested prefix |
| `pebsam_speed` | 1-D Katz (largest diffusion scale of the 8-D PE) | FP64 grouped rank-window, node-ID tie-break | equal PE values are grouped, so each group only needs `K+1` in-group and `K` per side; `O(N log N + NK log K)`, verified against brute force on sampled nodes |
| `none` | — | — | backbone-only control inside the *same* PEBSAM scaffold: identical input projection, two 64-dim layers, residual + ELU, dropout, classifier, but `pe_dim = 0`, no KNN and no gate |

The position encodings are computed once from the graph alone (labels never take part), cached by a
graph fingerprint plus a format version tag, and reused bit-identically by every seed and split. The
spatial branch aggregates neighbour features with feature attention and aggregates neighbour PEs
with distance-based weights; FiLM uses the aggregated PE to modulate the spatial features; an
adaptive gate fuses the structural and spatial representations, followed by a residual connection
and ELU.

## What Changed in This Release

`pebsam.py` now contains the revised **main-experiment** pipeline. Compared with the previous
single-file release it:

- searches `K` jointly with learning rate and dropout (5 × 4 × 5 = 100 candidates on seed-1 mean
  validation accuracy) instead of fixing `K = 2`;
- retrieves neighbours in FP64 with node-ID tie-breaking: `precise_ranked_knn` (chunked direct top-K,
  prefix-nested for every K) for PEBSAM, a grouped FP64 rank-window for PEBSAM-Speed;
- applies **strict** early stopping — a tie counts against the patience counter, and the first
  best-validation checkpoint is kept;
- caches every per-split run as content-addressed JSON, so the search and the formal evaluation can be
  resumed independently;
- ships the main accuracy experiment only: the ablation experiments of the development scripts
  (K sensitivity, PE replacement, component removal, random-neighbour retrieval) are not included.

Compared with the v1.0.0 modular release kept in [`legacy/`](legacy):

| Area | v1.0.0 modular release (`legacy/`) | Current `pebsam.py` |
| --- | --- | --- |
| Katz PE | adjacency taken as given (no self-loop removal / symmetrisation, no dedup or binarisation), `eigs` without a fixed start vector, `pe_dim = 1` uses the weakest scale `0.1·α_max` | removes self-loops, forces undirected, `sum_duplicates()` + binarises + sorts, `eigsh(..., v0=ones)`, and `pe_dim = 1` uses `0.9·α_max` |
| Laplacian PE | PyG `AddLaplacianEigenvectorPE` on the whole graph (mostly null modes when the graph has many components, e.g. Actor) | per-connected-component eigendecomposition, null modes dropped per component, positive modes globally sorted, sign-canonicalised, standardised |
| Other encodings | Katz, Laplacian | adds ASE and landmark shortest path (`ase`, `landmark_sp`) |
| Speed KNN | `top_1d_sorted.py` called at every forward pass, candidates include the node itself | precomputed once, FP64 grouped rank-window excluding self, verified against brute force |
| Protocol | fixed lr/dropout, 10 runs on one split | 5 × 4 × 5 joint HPO on seed-1 validation, 5 seeds × 10 official splits, strict early stopping |
| Backbones | separate `标准*.py` scripts | `GAT/GCN/GIN/GraphSAGE` switchable, plus the `none` control |
| Defaults | `offset_num = 8`, `temperature = 0.5` | `offset_num = 1`, `temperature = 0.25` |
| Diagnostics | — | homophily / overlap / isolated nodes, optional t-SNE, Actor efficiency benchmark |

The `v1.0.0` tag and its Zenodo record (version DOI: 10.5281/zenodo.22765921) keep the original modular code; the files under
[`legacy/`](legacy) are byte-identical to that upload.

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

- The repository ships the main accuracy experiment only; the ablation scripts are not included.
- The dataset is downloaded on the first run, which requires an internet connection.
- Katz positional encoding solves sparse linear systems and can be slow for large graphs; the result is cached under the result directory.
- Per-split runs are cached; deleting a run directory forces a clean recomputation.
- `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"` is set at the start of the code to resolve OpenMP library conflicts on Windows; it is harmless elsewhere.
- If no GPU is available, the program falls back to the CPU, though training is significantly slower.

## Paper

*From deformable sampling to positional encoding-based spatial aggregation in graph neural networks*

- Jinhua Wu, Xinliang Zhang (Henan Polytechnic University)
- *Neurocomputing*, Volume 716 (2027), Article 136000
- DOI: [10.1016/j.neucom.2026.136000](https://doi.org/10.1016/j.neucom.2026.136000)
- ScienceDirect: [https://www.sciencedirect.com/science/article/pii/S0925231226033989](https://www.sciencedirect.com/science/article/pii/S0925231226033989)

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
@article{WU2027136000,
  title   = {From deformable sampling to positional encoding-based spatial aggregation in graph neural networks},
  author  = {Wu, Jinhua and Zhang, Xinliang},
  journal = {Neurocomputing},
  year    = {2027},
  volume  = {716},
  pages   = {136000},
  doi     = {10.1016/j.neucom.2026.136000},
  url     = {https://www.sciencedirect.com/science/article/pii/S0925231226033989}
}
```

If you use the archived code, please cite the software release as well:

Software DOI: [10.5281/zenodo.22765920](https://doi.org/10.5281/zenodo.22765920) (latest version; v2.0.0 version DOI: [10.5281/zenodo.25408855](https://doi.org/10.5281/zenodo.25408855))

```bibtex
@software{wu2026pebsam,
  title   = {From deformable sampling to positional encoding-based spatial aggregation in graph neural networks},
  author  = {Wu, Jinhua and Zhang, Xinliang},
  year    = {2026},
  version = {v2.0.0},
  doi     = {10.5281/zenodo.22765920},
  url     = {https://doi.org/10.5281/zenodo.22765920}
}
```
