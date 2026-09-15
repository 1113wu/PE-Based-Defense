# Degraded but Not Entirely Ineffective: PE-Based Deformable Graph Neural Networks

> It addresses the fixed receptive field and over-squashing issues of conventional GNNs, and improves their applicability on heterophilous graphs.

![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Introduction

We provide two versions: PEBSAM and PEBSAM-Speed. PEBSAM-Speed is the accelerated variant for large-scale graph datasets.
We adopt Laplacian Positional Encoding and Katz Positional Encoding.


## Requirements

- Python 3.12+ (developed under Python 3.12; not tested on older versions)
- PyTorch 2.8.0 (developed under PyTorch 2.8.0; not tested on older versions)
- PyTorch Geometric 2.8.0.post1 (developed under PyTorch Geometric 2.8.0.post1; not tested on older versions)
- Windows / macOS / Linux
- The code automatically uses CUDA if an NVIDIA GPU is available; otherwise, it falls back to CPU.
- See `requirements.txt` for dependencies.

## Installation

```bash
git clone https://github.com/你的用户名/你的仓库.git
cd 你的仓库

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

The program will automatically download required datasets to the `./data` directory, and then execute the following steps in sequence:
1. Compute Katz positional encoding or Laplacian Positional Encoding for datasets.
2. Run experiments under multiple random seeds.
3. Perform 10-fold cross-validation for each seed.
4. Output the mean of each run and the final averaged results.

```bash
python Katz_PE_GAT+.py
```
Or
```bash
python Lap_PE_GAT+.py
```

## Configuration
The main hyperparameters are set in the `main()` function of ` Katz_PE_GAT+.py and Lap_PE_GAT+.py `:

| Parameter | Default | Description |
|---|---|---|
| `hidden_dim` | 64 | Hidden dimension |
| `pe_dim` | 8 | Dimension of Katz positional encoding |
| `layer_num` | 2 | Number of module layers |
| `k` | 2 | Number of spatial Top-K neighbors |
| `offset_num` | 4 | Number of spatial query offsets |
| `temperature` | 0.5 | Temperature for Top-K softmax |
| `dropout` | 0.5 | Dropout rate |
| `lr` | 0.005 | Learning rate |
| `weight_decay` | 5e-4 | Weight decay |
| `epochs` | 1000 | Maximum training epochs |
| `patience` | 100 | Patience for early stopping |
| `num_runs` | 10 | Number of runs with different random seeds |

## Switch Datasets
To switch between datasets, modify the line `dataset = ...` inside the `main()` function. Examples are shown below:
  For Chameleon, Squirrel, Actor, Cora, Citeseer, Pubmed.
```python
# Chameleon dataset
dataset = WikipediaNetwork(root='./data/Chameleon', name='chameleon', geom_gcn_preprocess=True)
data = dataset[0]
```
Replace it with the code below:
```python
# Squirrel dataset
dataset = WikipediaNetwork(root='./data/Squirrel', name='squirrel', geom_gcn_preprocess=True)
data = dataset[0]
```
For Texas, Wisconsin, Cornell.
```python
# Cora dataset
dataset = Planetoid(root='./data/Cora', name='Cora', split='geom-gcn')
data = dataset[0]
```
Replace it with the code below:
```python
dataset = WebKB(root='./data/Cornell', name='Cornell', transform=transform)
data = dataset[0]
load_geom_gcn_splits(data, 'Cornell', splits_dir='./data/Cornell/splits')
```
Do not forget to add the `load_geom_gcn_splits` function. We have already provided the code in the `main()` function; you only need to uncomment the corresponding lines.
## Conversion Between PEBSAM and PEBSAM-Speed Versions
To convert between the PEBSAM and PEBSAM-Speed versions, modify the line `PEBSAM(hidden_dim, pe_dim, k, offset_num, temperature, dropout)` inside the `Katz_PE_based_GAT_plus` class and `pe_dim = 8` inside the `main()` function (all in `Katz_PE_GAT+.py`).
- Examples are shown below:
```python
for _ in range(layer_num):
    self.layers.append(
        PEBSAM(hidden_dim, pe_dim, k, offset_num, temperature, dropout)
    )
pe_dim = 8
```
Replace it with the code below:
```python
for _ in range(layer_num):
    self.layers.append(
        PEBSAM_Speed(hidden_dim, pe_dim, k, offset_num, temperature, dropout)
    )
pe_dim = 1
```
## How to Embed Different GNN Baseline Models
You can embed different GNN baseline models by modify the class `PEBSAM` or `PEBDSAM_Speed` with your desired baseline model in `PEBSAM.py` or `PEBSAM_Speed.py`.
You only need to make one modification in the `__init__` function and one in the `forward` function. Examples are shown below:
```python
self.neighbor_gat = GATConv(hidden_dim, hidden_dim, heads=1, dropout=dropout, concat=False)
neighbor_agg = self.neighbor_gat(h, edge_index)
```
Replace it with the code below:
```python
self.neighbor_gcn = GCNConv(hidden_dim, hidden_dim)
neighbor_agg = self.neighbor_gcn(h, edge_index)
```
Your model will now switch from the default GAT+ to GCN+. We have provided the corresponding code. You only need to uncomment the relevant lines.

## Project Structure
```text
your-project/
├── Katz_PE_GAT+.py                              # Main program: model definition, training, and evaluation.The default model is GAT+.(Katz PE)
├── Lap_PE_GAT+.py                               # Main program: model definition, training, and evaluation.The default model is GAT+.(Laplacian PE)
├── requirements.txt      
├── README.md
├── LICENSE
├── .gitignore    
├── Katz_Compute metrics and visualization.py    
├── Lap_Compute metrics and visualization.py
├── PEBSAM_Speed.py
├── PEBSAM.py
├── Film.py
├── GAT_Style_agg.py 
├── top_1d_sorted.py   
├── differentiable_topk.py  
├── Katz_PE.py 
├── 标准GAT.py                                    #Baseline GAT
├── 标准GCN.py                                    #Baseline GCN
├── 标准GIN.py                                    #Baseline GIN
├── 标准GraphSAGE.py                              #Baseline GraphSAGE
└── load_geom_gcn_splits.py                      #Used to load the Geom-GCN splits for the Texas, Wisconsin, and Cornell datasets.     
```

## Notes
- The dataset will be automatically downloaded on the first run, which requires an internet connection. Cache files will be generated under the `./data` directory.
- Katz positional encoding involves solving sparse matrices. Computation can be slow for graphs with many nodes; please be patient.
- `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"` is set at the start of the code to resolve OpenMP library conflicts on Windows. This line can also be retained for non-Windows environments.
- If no GPU is available, the program will automatically fall back to the CPU, though training speed will be significantly reduced.

## Paper
For more details, please refer to our paper:
- arXiv: [https://arxiv.org/pdf/2609.13712](https://arxiv.org/pdf/2609.13712)
- DOI: [paper link](https://doi.org/xx.xxxx/xxx)

## Contributing
-	Issues and pull requests are welcome.
-	If you find any bugs or have suggestions for improvement, feel free to open an issue.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Author

- Jinhua Wu
- GitHub：[@1113wu](https://github.com/1113wu)
- 邮箱：212507010028@home.hpu.edu.cn

## Citation
If you find our work useful in your research, please cite our paper:

```bibtex
@misc{wu2026degradedentirelyineffectivepebased,
      title={Degraded but Not Entirely Ineffective: PE-Based Deformable Graph Neural Networks}, 
      author={Jinhua Wu and Xinliang Zhang},
      year={2026},
      eprint={2609.13712},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2609.13712}, 
}
