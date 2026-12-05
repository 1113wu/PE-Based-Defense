# -*- coding: utf-8 -*-
"""论文主实验：四骨干 / PEBSAM / PEBSAM-Speed 的节点分类准确率实验。

本文件是主实验的自包含版本，不包含任何消融实验代码：删除了 K 敏感性、PE 替换、
组件（无FiLM / 平均融合 / 拼接融合 / 纯结构 / 纯空间）与随机邻居检索等消融分支
及其入口，也删除了对外部消融脚本的依赖。数据加载、位置编码、模型定义、训练循环、
HPO 与 5 种子 × 10 划分评估均与原代码一致，训练协议未改变。
"""


import os
import csv
import json
import hashlib
import gc
import time
import platform
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import WikipediaNetwork, WebKB, Planetoid
import matplotlib.pyplot as plt
from torch_geometric.datasets import Actor
from torch_geometric.nn import GATConv, GCNConv, GINConv, SAGEConv
from scipy.sparse.linalg import eigs
import numpy as np
import random
import urllib.request
from torch_geometric.transforms import NormalizeFeatures


from pathlib import Path
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, remove_self_loops


from torch_geometric.utils import remove_self_loops, to_undirected
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import connected_components, shortest_path
from sklearn.preprocessing import StandardScaler


import itertools


# ==================== PyCharm 一键运行配置 ====================
# 单数据集默认 Cora；要批量运行，直接填写 DATASETS 列表（非空时覆盖 DATASET_NAME）。
DATASET_NAME = "cora"
DATASETS = []  # 例如 ["actor", "cora", "citeseer"]
ALL_DATASETS = ["actor", "cora", "citeseer", "pubmed", "texas", "wisconsin",
                "cornell", "chameleon_filtered", "squirrel_filtered"]
MODEL_VARIANT = "pebsam"  # none / pebsam / pebsam_speed
GNN_BACKBONE = "gat"      # gat / gcn / gin / graphsage
PE_TYPE = "katz"          # katz / laplacian / ase / landmark_sp；none 忽略
RUN_TRAINING = True
HPO_ENABLED = True                    # False: 只读取相同协议下已完成的选参结果
HPO_RUN_FINAL_FIVE_SEEDS = True       # False: 只做HPO，不计算test accuracy
HPO_RESUME = True
HPO_GRID_MAX_CONFIGS = 2000
# 公共训练设置。修改搜索范围/训练参数只需改这里。
LR_SPACE = [0.001, 0.005, 0.01, 0.02, 0.05]
DROPOUT_SPACE = [0.1, 0.3, 0.5, 0.7]
K_SPACE = [2, 4, 8, 12, 16]
WEIGHT_DECAY = 5e-4
HIDDEN_DIM = 64
LAYER_NUM = 2
PE_DIM = 8
OFFSET_NUM = 1
TEMPERATURE = 0.25
HPO_MAX_EPOCHS = 1000
HPO_PATIENCE = 100  # 连续100轮未严格超过历史最高验证准确率则早停（持平也计数）
SEEDS = [12346, 12347, 12348, 12349, 12350]
PE_CACHE_VERSION = "multi-pe-v2-component-laplacian"
TRANSFORM_NAME = "none"
FORCE_GEOM_GCN_WEBKB_SPLITS = False
KNN_CHUNK_SIZE = 128
KATZ_DISK_CACHE = True
VERIFY_SPEED_KNN = True
SAVE_GRAPH_DIAGNOSTICS = True
SAVE_TSNE = False
# 仅 Actor、GAT、Katz 的效率测试，与原代码范围一致。
RUN_EFFICIENCY_BENCHMARK = False
EFFICIENCY_ONLY_DATASET = "actor"
EFFICIENCY_SPLIT_INDEX = 0
EFFICIENCY_SEED = 20261023
EFFICIENCY_WARMUP_STEPS = 10
EFFICIENCY_TRAIN_STEPS = 30
EFFICIENCY_INFERENCE_STEPS = 50
EFFICIENCY_USE_TUNED_HPARAMS = True
EFFICIENCY_FALLBACK_LR = .005
EFFICIENCY_FALLBACK_DROPOUT = .5
EFFICIENCY_FALLBACK_K = 2
EFFICIENCY_MEASURE_COLD_KATZ_WHEN_CACHED = True
OUTPUT_FOLDER = "backbone_speed_aligned_fixed025_v2_strict"
# ==================== 以下为实现 ====================

STRICT_EARLY_STOP = "strict_improvement_only_equal_counts_keep_first_best_checkpoint"


def normalize_masks(data, expected_splits=10):
    """统一保证布尔掩码形状为 [N, 10]，不生成随机划分。"""
    for attr in ("train_mask", "val_mask", "test_mask"):
        mask = getattr(data, attr, None)
        if mask is None:
            raise ValueError(f"当前数据集缺少 {attr}；不能擅自生成随机划分")
        if not isinstance(mask, torch.Tensor):
            mask = torch.as_tensor(mask)
        if mask.ndim != 2:
            raise ValueError(f"{attr} 应为10组官方划分，实际 shape={tuple(mask.shape)}")
        n = data.num_nodes
        if tuple(mask.shape) == (n, expected_splits):
            pass
        elif tuple(mask.shape) == (expected_splits, n):
            mask = mask.T
        else:
            raise ValueError(f"{attr} shape={tuple(mask.shape)}，预期 [{n},10] 或 [10,{n}]")
        setattr(data, attr, mask.contiguous().bool())
    for split in range(expected_splits):
        a, b, c = (getattr(data, name)[:, split] for name in ("train_mask", "val_mask", "test_mask"))
        if not (a.any() and b.any() and c.any()):
            raise ValueError(f"Split {split+1}: 存在空的 train/val/test 集")
        if (a & b).any() or (a & c).any() or (b & c).any():
            raise ValueError(f"Split {split+1}: train/val/test 有交叉")
    return data


def load_geom_gcn_splits(data, dataset_name, splits_dir=None):
    """WebKB 可选的 Geom-GCN 10 组原始 NPZ 划分；缓存后离线可用。"""
    name = dataset_name.lower()
    if name not in ("texas", "wisconsin", "cornell"):
        raise ValueError("load_geom_gcn_splits 仅用于 Texas/Wisconsin/Cornell")
    if splits_dir is None:
        splits_dir = Path(__file__).resolve().parent / "data" / dataset_name.capitalize() / "splits"
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    masks = {key: [] for key in ("train_mask", "val_mask", "test_mask")}
    base = "https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master/splits/"
    for idx in range(10):
        filename = f"{name}_split_0.6_0.2_{idx}.npz"
        local = splits_dir / filename
        if not local.exists():
            try:
                print(f"下载 Geom-GCN 划分: {filename}")
                urllib.request.urlretrieve(base + filename, str(local))
            except Exception as exc:
                raise RuntimeError(f"无法下载 {filename}，请确认网络或将其手动放入 {splits_dir}") from exc
        with np.load(local, allow_pickle=False) as f:
            for key in masks:
                arr = np.asarray(f[key]).reshape(-1)
                if arr.size != data.num_nodes:
                    raise ValueError(f"{filename}: {key} 长度异常: {arr.size}")
                masks[key].append(torch.from_numpy(arr.copy()).bool())
    for key, values in masks.items():
        setattr(data, key, torch.stack(values, dim=1))
    return normalize_masks(data)


def load_dataset(name):
    project_dir = Path(__file__).resolve().parent
    name = name.lower().replace("-", "_")
    transform = None if TRANSFORM_NAME == "none" else NormalizeFeatures() if TRANSFORM_NAME == "normalize_features" else None
    if TRANSFORM_NAME not in ("none", "normalize_features"):
        raise ValueError("TRANSFORM_NAME 只能为 none / normalize_features")

    if name in ("chameleon_filtered", "squirrel_filtered"):
        path = project_dir / "yandex_heterophilous_data" / f"{name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"找不到 Yandex 官方 NPZ: {path}")
        with np.load(path, allow_pickle=False) as f:
            x = torch.from_numpy(f["node_features"].copy()).float()
            y = torch.from_numpy(f["node_labels"].copy()).long().view(-1)
            edges = np.asarray(f["edges"])
            if edges.ndim != 2 or edges.shape[1] != 2:
                raise ValueError(f"边数组预期 [E,2], 得到 {edges.shape}")
            ei = torch.from_numpy(edges.T.copy()).long()
            data = Data(x=x, y=y, edge_index=ei,
                        train_mask=torch.from_numpy(f["train_masks"].copy()),
                        val_mask=torch.from_numpy(f["val_masks"].copy()),
                        test_mask=torch.from_numpy(f["test_masks"].copy()))
        if transform is not None:
            data = transform(data)
    elif name == "actor":
        data = Actor(root=str(project_dir / "data" / "Actor"), transform=transform)[0]
    elif name in ("cora", "citeseer", "pubmed"):
        pygnames = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}
        data = Planetoid(root=str(project_dir / "data" / pygnames[name]), name=pygnames[name],
                        split="geom-gcn", transform=transform)[0]
    elif name in ("texas", "wisconsin", "cornell"):
        formal = name.capitalize()
        data = WebKB(root=str(project_dir / "data" / formal), name=formal, transform=transform)[0]

        # 不能仅判断 train_mask / val_mask / test_mask 属性是否存在。
        # 必须验证三者均为 10 组非空、互不重叠的公开划分（允许 [N,10] 或 [10,N]）。
        # 标准 PyG WebKB 已提供 [N,10]，直接使用即可；本地缓存异常时才回退下载。
        if FORCE_GEOM_GCN_WEBKB_SPLITS:
            print(f"[{formal}] 已要求强制加载原始 Geom-GCN 官方 10 组划分")
            data = load_geom_gcn_splits(data, formal)
        else:
            try:
                normalize_masks(data)
                print(f"[{formal}] 已验证 PyG 内置 10 组官方划分，直接复用")
            except (ValueError, TypeError) as exc:
                print(f"[{formal}] 内置划分不可用（{exc}）")
                print(f"[{formal}] 自动读取/下载 Geom-GCN 官方 10 组划分")
                data = load_geom_gcn_splits(data, formal)
    else:
        raise ValueError(f"未知数据集: {name}")
    data.x = data.x.float()
    data.y = data.y.long().view(-1)
    normalize_masks(data)
    data.edge_index, _ = remove_self_loops(data.edge_index)
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    assert data.is_undirected()
    print(f"数据集={name} 节点={data.num_nodes} 维度={data.num_features} "
          f"类别={int(data.y.max())+1} 无向边条目={data.edge_index.shape[1]} 划分=10")
    return data


def compute_katz_pe(edge_index, num_nodes, pe_dim=8, beta=1.0):
    """
    标准多尺度 Katz 中心性位置编码（无向图）
    """
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    row, col = edge_index.cpu().numpy()
    values = np.ones(row.shape[0], dtype=np.float64)
    adj = sp.csr_matrix((values, (row, col)), shape=(num_nodes, num_nodes))
    adj.sum_duplicates()
    adj.data[:] = 1.0  # 二值图，避免重复边加权
    adj.sort_indices()
    is_symmetric = (adj != adj.T).nnz == 0
    print(f"邻接矩阵是否对称: {is_symmetric}")

    try:
        eigenvalues = eigsh(adj, k=1, which='LM', return_eigenvectors=False,
                            v0=np.ones(num_nodes, dtype=np.float64))
        lambda_max = max(abs(eigenvalues[0]), 1e-6)
        print(f"lambda_max = {lambda_max:.6f}")
    except Exception as e:
        print(f"eigs failed: {e}")
        rho_upper = float(np.asarray(adj.sum(axis=1)).max())
        lambda_max = rho_upper if rho_upper > 0 else 1.0
        print(f"Fallback lambda_max = {lambda_max}")

    alpha_max = 0.9 / lambda_max
    if pe_dim == 1:
        # Speed 单尺度 Katz：取与8维版本相同的最大扩散尺度（末列）。
        # 不使用 linspace(..., num=1) 默认的最小 alpha，避免1维信号过弱。
        alphas = np.array([0.9 * alpha_max], dtype=np.float64)
    else:
        # 维度>=2 时保持原 PEBSAM 使用的多尺度 Katz 参数不变。
        alphas = np.linspace(0.1 * alpha_max, 0.9 * alpha_max, pe_dim)

    katz_pe = np.zeros((num_nodes, pe_dim), dtype=np.float32)
    I = sp.eye(num_nodes, format='csr')
    b = beta * np.ones(num_nodes)

    for i, alpha in enumerate(alphas):
        M = I - alpha * adj
        try:
            x = sp.linalg.spsolve(M, b)
        except Exception as e:
            raise RuntimeError(f"Katz求解失败: alpha[{i}]={alpha:.4e}") from e
        if not np.isfinite(x).all():
            raise RuntimeError(f"Katz求解出现NaN/Inf: alpha[{i}]={alpha:.4e}")
        katz_pe[:, i] = x

    scaler = StandardScaler()
    katz_pe = scaler.fit_transform(katz_pe)
    return torch.from_numpy(katz_pe).float()


def _graph_fingerprint(edge_index, num_nodes, pe_dim, beta):
    """与输入边顺序无关的无向二值邻接矩阵签名，防止误用旧缓存。"""
    row, col = edge_index.detach().cpu().numpy()
    adj = sp.csr_matrix((np.ones(len(row), dtype=np.uint8), (row, col)),
                        shape=(num_nodes, num_nodes))
    adj.sum_duplicates()
    adj.data[:] = 1
    adj.sort_indices()
    h = hashlib.sha256()
    version = "katz-v3-speed-d1-alpha90" if pe_dim == 1 else "katz-v2"
    h.update(f"{version}|n={num_nodes}|dim={pe_dim}|beta={beta}".encode())
    for arr in (adj.indptr, adj.indices, adj.data):
        h.update(np.asarray(arr).tobytes())
    return h.hexdigest()


def load_or_compute_katz(edge_index, num_nodes, pe_dim, result_dir, beta=1.0):
    """只由无标签图结构产生 PE，磁盘命中时严格复用同一份张量。"""
    fingerprint = _graph_fingerprint(edge_index, num_nodes, pe_dim, beta)
    path = result_dir / f"katz_pe_{fingerprint[:20]}.npy"
    if KATZ_DISK_CACHE and path.is_file():
        arr = np.load(path, allow_pickle=False)
        if arr.shape != (num_nodes, pe_dim) or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError(f"Katz PE 缓存文件损坏: {path}")
        print(f"[Katz] 复用缓存（所有种子完全相同）: {path}")
        pe = torch.from_numpy(arr.copy())
    else:
        print("[Katz] 使用无向图计算一次固定 PE（所有种子共用）...")
        pe = compute_katz_pe(edge_index, num_nodes, pe_dim=pe_dim, beta=beta)
        if not torch.isfinite(pe).all():
            raise ValueError("Katz PE 包含 NaN/Inf")
        if KATZ_DISK_CACHE:
            np.save(path, pe.numpy())
            print(f"[Katz] 已写入缓存: {path}")
    digest = hashlib.sha256(pe.numpy().tobytes()).hexdigest()
    print(f"[Katz] Tensor SHA256={digest}")
    return pe, digest


def _make_undirected_binary_adjacency(edge_index, num_nodes):
    """四种 PE 共用同一份无向、无自环、二值邻接矩阵。"""
    ei, _ = remove_self_loops(edge_index.detach().cpu())
    ei = to_undirected(ei, num_nodes=num_nodes)
    row, col = ei.numpy()
    a = sp.csr_matrix((np.ones(len(row), dtype=np.float64), (row, col)),
                      shape=(num_nodes, num_nodes))
    a.sum_duplicates()
    a.data[:] = 1.0
    a.sort_indices()
    assert (a != a.T).nnz == 0, "PE 必须来自无向图"
    return a


def _canonicalize_signs(vectors):
    """减少特征向量 +/- 随机符号对跨运行 PE 距离的影响。"""
    vec = np.asarray(vectors, dtype=np.float64).copy()
    for c in range(vec.shape[1]):
        pivot = int(np.argmax(np.abs(vec[:, c])))
        if vec[pivot, c] < 0:
            vec[:, c] *= -1
    return vec


def _standardize_pe(pe, n, dim):
    pe = np.asarray(pe, dtype=np.float64)
    if pe.shape != (n, dim):
        raise ValueError(f"PE shape {pe.shape}, expected {(n,dim)}")
    if not np.isfinite(pe).all():
        raise ValueError("PE 含有 NaN/Inf，禁止用错误编码训练")
    out = StandardScaler().fit_transform(pe).astype(np.float32)
    return torch.from_numpy(out.copy())


def compute_laplacian_pe(a, pe_dim):
    """归一化 Laplacian PE；按连通分量计算并选全图最小的正特征模态。

    在 Actor 等高度不连通图上，不采用原来固定请求 d+64 个全图 eigenvectors
    的方式（分量数超过 64 时可能只得到零特征值）。每个非孤立连通分量
    的零模态单独丢弃，再在所有分量的正特征模态中按特征值全局排序。
    """
    n = a.shape[0]
    if not 1 <= pe_dim < n:
        raise ValueError("Laplacian PE 需要 1 <= pe_dim < N")
    ncomp, labels = connected_components(a, directed=False)
    candidates = []
    for comp_id in range(ncomp):
        nodes = np.where(labels == comp_id)[0]
        m = int(nodes.size)
        if m <= 1:
            continue  # 孤立节点没有非平凡零模态之外的局部结构。
        sub = a[nodes, :][:, nodes].tocsr()
        degrees = np.asarray(sub.sum(axis=1)).reshape(-1)
        inv_sqrt = np.reciprocal(np.sqrt(degrees), where=degrees > 0,
                                  out=np.zeros_like(degrees))
        norm = sp.diags(inv_sqrt, format="csr")
        lap = sp.eye(m, format="csr") - norm @ sub @ norm
        if m <= 128 or m <= pe_dim + 1:
            eigvals, eigvecs = np.linalg.eigh(lap.toarray())
        else:
            take = min(m - 1, pe_dim + 1)
            try:
                eigvals, eigvecs = eigsh(lap, k=take, which="SM", tol=1e-7,
                                        v0=np.ones(m, dtype=np.float64))
            except Exception as exc:
                raise RuntimeError(
                    f"Laplacian 分量 {comp_id}（{m} 节点）的 eigsh 失败") from exc
        positive = np.flatnonzero(eigvals > 1e-8)
        pos_order = positive[np.argsort(eigvals[positive], kind="stable")][:pe_dim]
        for j in pos_order:
            candidates.append((float(eigvals[j]), comp_id, int(j), nodes,
                               np.asarray(eigvecs[:, j], dtype=np.float64)))
    if len(candidates) < pe_dim:
        raise RuntimeError(
            f"Laplacian 可用的非零结构特征模态仅 {len(candidates)} 个，"
            f"但要求 d={pe_dim}；请检查图是否基本无边。")
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    pe = np.zeros((n, pe_dim), dtype=np.float64)
    for coord, (_, comp_id, j, nodes, vector) in enumerate(candidates[:pe_dim]):
        pe[nodes, coord] = vector
    pe = _canonicalize_signs(pe)
    print(f"[Laplacian] 连通分量={ncomp}，按各分量正特征模态全局选取 d={pe_dim}")
    return _standardize_pe(pe, n, pe_dim)


def compute_ase_pe(a, pe_dim):
    """邻接谱绝对值最大的 d 个特征值，保留负谱，坐标乘 sqrt(|lambda|)。"""
    n = a.shape[0]
    if not 1 <= pe_dim < n:
        raise ValueError("ASE 需要 1 <= pe_dim < N")
    if n <= 128:
        values, vectors = np.linalg.eigh(a.toarray())
    else:
        values, vectors = eigsh(a, k=pe_dim, which="LM", tol=1e-7,
                                v0=np.ones(n, dtype=np.float64))
    order = np.argsort(-np.abs(values), kind="stable")[:pe_dim]
    vec = _canonicalize_signs(vectors[:, order])
    pe = vec * np.sqrt(np.abs(values[order]))[None, :]
    return _standardize_pe(pe, n, pe_dim)


def compute_landmark_sp_pe(a, pe_dim):
    """确定性 degree-first + farthest-point 锚点，图最短路，非随机游走。"""
    n = a.shape[0]
    if not 1 <= pe_dim <= n:
        raise ValueError("LSP 需要 1 <= pe_dim <= N")
    deg = np.diff(a.indptr)
    first = int(np.argmax(deg))
    anchors = [first]
    dist_columns = [np.asarray(shortest_path(a, directed=False, unweighted=True,
                                             indices=first)).reshape(-1)]
    chosen = np.zeros(n, dtype=bool)
    chosen[first] = True
    for _ in range(1, pe_dim):
        nearest = np.min(np.stack(dist_columns, axis=1), axis=1)
        nearest[chosen] = -1.0
        # 不可达 inf 优先选，覆盖多个分量；并列时按最小节点 ID 确定性选择。
        nxt = int(np.argmax(nearest))
        chosen[nxt] = True
        anchors.append(nxt)
        dist_columns.append(np.asarray(shortest_path(a, directed=False, unweighted=True,
                                                      indices=nxt)).reshape(-1))
    dist = np.stack(dist_columns, axis=1)
    finite = dist[np.isfinite(dist)]
    unreachable = float(finite.max() + 1) if finite.size else 1.0
    dist[~np.isfinite(dist)] = unreachable
    print(f"[LSP] deterministic anchors={anchors}, unreachable_value={unreachable}")
    return _standardize_pe(dist, n, pe_dim)


def load_or_compute_pe(edge_index, num_nodes, pe_dim, result_dir, pe_type="katz", beta=1.0):
    """标签无关、种子无关的静态 PE，按编码类型独立缓存。"""
    if pe_type not in ("katz", "laplacian", "ase", "landmark_sp"):
        raise ValueError(f"不支持的位置编码 PE_TYPE={pe_type}")
    if pe_type == "katz":
        return load_or_compute_katz(edge_index, num_nodes, pe_dim, result_dir, beta)
    a = _make_undirected_binary_adjacency(edge_index, num_nodes)
    graph_digest = _graph_fingerprint(edge_index, num_nodes, pe_dim, beta)
    signature = hashlib.sha256(
        f"{PE_CACHE_VERSION}|{pe_type}|{graph_digest}|d={pe_dim}|standard_scaler".encode()
    ).hexdigest()
    cache_path = result_dir / f"{pe_type}_pe_{signature[:20]}.npy"
    if KATZ_DISK_CACHE and cache_path.is_file():
        arr = np.load(cache_path, allow_pickle=False)
        if arr.shape != (num_nodes, pe_dim) or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError(f"PE 缓存异常：{cache_path}")
        pe = torch.from_numpy(arr.copy())
        print(f"[{pe_type}] 读取缓存：{cache_path}")
    else:
        print(f"[{pe_type}] 在同一无向二值图上计算一次 PE ...")
        if pe_type == "laplacian":
            pe = compute_laplacian_pe(a, pe_dim)
        elif pe_type == "ase":
            pe = compute_ase_pe(a, pe_dim)
        else:
            pe = compute_landmark_sp_pe(a, pe_dim)
        if KATZ_DISK_CACHE:
            np.save(cache_path, pe.numpy())
            print(f"[{pe_type}] 保存缓存：{cache_path}")
    digest = hashlib.sha256(pe.numpy().tobytes()).hexdigest()
    print(f"[{pe_type}] PE SHA256={digest}")
    return pe, digest


def compute_graph_diagnostics(edge_index, labels, knn_indices, knn_weights):
    """三项指标只用于数据分析；标签不参与 PE 和 KNN 邻居检索。"""
    y = labels.detach().view(-1).cpu().long()
    ix = knn_indices.detach().cpu().long()
    weights = knn_weights.detach().cpu().float()
    n, k = ix.shape
    if y.numel() != n or weights.shape != (n, k):
        raise ValueError("KNN 形状与标签数不匹配")
    if (ix == torch.arange(n)[:, None]).any():
        raise AssertionError("KNN 包含自身节点")
    if (ix < 0).any() or (ix >= n).any():
        raise ValueError("KNN 索引越界")
    if not torch.allclose(weights.sum(1), torch.ones(n), atol=1e-5):
        raise AssertionError("KNN Softmax 权重未归一")

    same_knn = (y[ix] == y[:, None]).float()
    hom_unweighted = same_knn.mean(dim=1).mean().item()
    hom_weighted = (weights * same_knn).sum(dim=1).mean().item()

    # 与 PEBSAM 相同的无向无自环图；结构邻居去重，避免双向/重复边多次计数。
    edges = edge_index.detach().cpu()
    edges, _ = remove_self_loops(edges)
    edges = to_undirected(edges, num_nodes=n)
    row, col = edges.numpy()
    A = sp.csr_matrix((np.ones(len(row), dtype=np.uint8), (row, col)), shape=(n, n))
    A.sum_duplicates()
    A.data[:] = 1
    A.sort_indices()
    degrees = np.diff(A.indptr)
    nonisolated = degrees > 0

    y_np = y.numpy()
    same_edges = (y_np[row] == y_np[col]).astype(np.float64)
    count_same = np.bincount(row, weights=same_edges, minlength=n)
    per_node = np.zeros(n, dtype=np.float64)
    per_node[nonisolated] = count_same[nonisolated] / degrees[nonisolated]
    # 按原稿 1/N sum_i 的定义，孤立节点贡献 0；同时报告跳过孤立节点的版本。
    node_hom_all = float(per_node.mean())
    node_hom_nonisolated = float(per_node[nonisolated].mean()) if nonisolated.any() else float('nan')

    # 原论文 Overlap Ratio(i) = |N_spa(i) ∩ N_str(i)| / K
    # 这里按每个空间近邻是否与当前节点存在无向边判断，避免逐节点 Python 集合操作。
    rows = np.repeat(np.arange(n, dtype=np.int64), k)
    cols = ix.numpy().reshape(-1)
    # SciPy CSR 成对高级索引在不同版本/矩阵类型下可能返回
    # numpy.matrix、numpy.ndarray 或 scipy.sparse 对象。
    # 不能无条件调用 .toarray()：numpy.matrix 不具有这个方法。
    selected = A[rows, cols]
    if sp.issparse(selected):
        selected = selected.toarray()
    membership = np.asarray(selected).reshape(-1) > 0
    if membership.size != n * k:
        raise RuntimeError(
            f"CSR 邻接查找返回 {membership.size} 项，预期 {n*k} 项"
        )
    overlap_count = membership.reshape(n, k).sum(axis=1)
    overlap_ratio = float(np.mean(overlap_count / k))
    return {
        "num_nodes": int(n), "K": int(k),
        "knn_label_homophily_unweighted": hom_unweighted,
        "knn_label_homophily_weighted": hom_weighted,
        "overlap_ratio": overlap_ratio,
        "node_homophily_all_nodes_isolated_zero": node_hom_all,
        "node_homophily_nonisolated_only": node_hom_nonisolated,
        "num_isolated_nodes": int((~nonisolated).sum()),
        "num_directed_edge_entries_after_undirected": int(A.nnz),
        "definitions": {
            "knn_label_homophily_unweighted": "mean_i (1/K) sum_{j in PE-KNN(i)} 1[y_i=y_j]",
            "knn_label_homophily_weighted": "mean_i sum_j w_ij 1[y_i=y_j], temperature=model temperature",
            "overlap_ratio": "mean_i |PE-KNN(i) intersect structural-1hop(i)| / K",
            "node_homophily_all_nodes_isolated_zero": "mean_i same-label-1hop(i)/degree(i); isolated=0",
            "node_homophily_nonisolated_only": "mean over degree>0 nodes only",
        },
    }


def differentiable_topk(query, reference, k, temperature=1.0, exclude_self=True):
    """
    query:     [N, M, D]
    reference: [N, D]
    返回 indices: [N, M, K]，weights: [N, M, K]
    """
    if query.ndim != 3 or reference.ndim != 2:
        raise ValueError("query 应为 [N,M,D]，reference 应为 [N,D]")
    n, num_offsets, d = query.shape
    if reference.shape != (n, d):
        raise ValueError("query 与 reference 必须一一对应同一批节点")
    if not (0 < k <= n - int(exclude_self)):
        raise ValueError(f"非法 K={k}，N={n}，exclude_self={exclude_self}")
    if temperature <= 0:
        raise ValueError("temperature 必须大于 0")

    dist = torch.cdist(query, reference.unsqueeze(0)).square()   # [N,M,N]

    if exclude_self:
        node_ids = torch.arange(n, device=query.device)
        dist[node_ids, :, node_ids] = float("inf")

    indices = torch.topk(dist, k=k, dim=-1, largest=False).indices
    dist_k = dist.gather(dim=-1, index=indices)

    dist_k_centered = dist_k - dist_k.min(dim=-1, keepdim=True).values
    weights = F.softmax(-dist_k_centered / temperature, dim=-1)
    weights = weights.clamp(min=1e-8)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return indices, weights


class GATAggregator(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.lin_center = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)
        self.att = nn.Parameter(torch.Tensor(1, out_dim * 2))
        self.dropout = dropout
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_center.weight)
        nn.init.xavier_uniform_(self.lin_neigh.weight)
        nn.init.xavier_uniform_(self.att)

    def forward(self, center_h, neigh_h):
        Wh_center = self.lin_center(center_h)
        Wh_neigh = self.lin_neigh(neigh_h)
        concat = torch.cat([Wh_center, Wh_neigh], dim=-1)
        e = F.leaky_relu((concat * self.att).sum(dim=-1), negative_slope=0.2)
        alpha = F.softmax(e, dim=-1)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        out = (alpha.unsqueeze(-1) * Wh_neigh).sum(dim=-2)
        return out


class FiLM(nn.Module):
    def __init__(self, pe_dim, feat_dim):
        super().__init__()
        self.gamma_net = nn.Linear(pe_dim, feat_dim)
        self.beta_net  = nn.Linear(pe_dim, feat_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.gamma_net.weight)
        nn.init.constant_(self.gamma_net.bias, 1.0)
        nn.init.xavier_uniform_(self.beta_net.weight)
        nn.init.constant_(self.beta_net.bias, 0.0)

    def forward(self, feat, pe_cond):
        gamma = self.gamma_net(pe_cond)
        beta  = self.beta_net(pe_cond)
        return gamma * feat + beta


class SpatialGATLayer(nn.Module):
    """
    不使用可学习偏移，直接以 PE 自身为查询点，重复 offset_num 次，
    通过 Dropout 和多偏移注意力实现隐式集成。
    """
    def __init__(self, hidden_dim, pe_dim, k=8, offset_num=2, temperature=1.0, dropout=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.k = k
        self.offset_num = offset_num
        self.temperature = temperature
        self.spatial_gat = GATAggregator(hidden_dim, hidden_dim, dropout)
        self.film = FiLM(pe_dim, hidden_dim)
        self.lin_offset_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_offset_key  = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.neighbor_gat = GATConv(hidden_dim, hidden_dim, heads=1, dropout=dropout, concat=False)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        self.dropout = dropout
        self.last_g_mean = 0.0

    def forward(self, h, pe, edge_index, cached_indices=None, cached_weights=None):
        N = h.size(0)

        query_coords = pe.unsqueeze(1).expand(-1, self.offset_num, -1)  # (N, offset_num, pe_dim)

        if cached_indices is None or cached_weights is None:
            indices, topk_weights = differentiable_topk(query_coords, pe, self.k, self.temperature,
                                                       exclude_self=True)
        else:
            indices = cached_indices.unsqueeze(1).expand(-1, self.offset_num, -1)
            topk_weights = cached_weights.unsqueeze(1).expand(-1, self.offset_num, -1)

        actual_k = indices.size(-1)

        neigh_h = h[indices.reshape(-1)].view(N, self.offset_num, actual_k, -1)
        center_h = h.unsqueeze(1).unsqueeze(2).expand(-1, self.offset_num, actual_k, -1)

        feat_agg = self.spatial_gat(center_h, neigh_h)
        neigh_pe = pe[indices.reshape(-1)].view(N, self.offset_num, actual_k, -1)
        pe_agg = (topk_weights.unsqueeze(-1) * neigh_pe).sum(dim=-2)
        feat_modulated = self.film(feat_agg, pe_agg)

        query = self.lin_offset_query(h).unsqueeze(1)
        keys  = self.lin_offset_key(feat_modulated)
        att_scores = (query * keys).sum(dim=-1) / np.sqrt(self.hidden_dim)
        att_weights = F.softmax(att_scores, dim=-1).unsqueeze(-1)
        spatial_agg = (att_weights * feat_modulated).sum(dim=1)

        neighbor_agg = self.neighbor_gat(h, edge_index)
        neighbor_agg = F.dropout(neighbor_agg, p=self.dropout, training=self.training)

        g = self.gate(torch.cat([neighbor_agg, spatial_agg], dim=-1))
        fused = g * neighbor_agg + (1 - g) * spatial_agg

        h_new = fused + h
        h_new = F.elu(h_new)
        return h_new


class SpatialGAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, pe_dim, layer_num=2,
                 k=8, offset_num=2, temperature=1.0, dropout=0.5):
        super().__init__()
        self.embed = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList()
        for _ in range(layer_num):
            self.layers.append(SpatialGATLayer(hidden_dim, pe_dim, k, offset_num, temperature, dropout))
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, x, pe, edge_index, cached_indices=None, cached_weights=None):
        h = self.embed(x)
        h = F.dropout(h, p=self.dropout, training=self.training)
        for layer in self.layers:
            h = layer(h, pe, edge_index, cached_indices, cached_weights)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)


def make_graph_conv(backbone, hidden_dim, dropout):
    """PyG 官方算子；所有卷积的输入/输出隐藏维度一致，均为64（由 main 设置）。"""
    backbone = backbone.lower()
    if backbone == "gat":
        # 严格复用旧 SpatialGATLayer.neighbor_gat 的参数定义。
        return GATConv(hidden_dim, hidden_dim, heads=1, dropout=dropout, concat=False)
    if backbone == "gcn":
        return GCNConv(hidden_dim, hidden_dim)
    if backbone == "gin":
        # 官方 GINConv 要求传入 MLP；不额外引入 BatchNorm，以免改变公共训练协议。
        mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                            nn.Linear(hidden_dim, hidden_dim))
        return GINConv(mlp, train_eps=True)
    if backbone == "graphsage":
        return SAGEConv(hidden_dim, hidden_dim, aggr="mean")
    raise ValueError(f"未知 GNN_BACKBONE={backbone}")


class SpatialGNNWithBackbone(SpatialGAT):
    """仅替换图结构分支的官方 PyG 算子，其余 PEBSAM 逻辑完全继承旧代码。"""
    def __init__(self, *args, backbone, **kwargs):
        super().__init__(*args, **kwargs)
        if backbone == "gat":
            raise ValueError("旧 GAT 必须直接实例化 SpatialGAT 以保持代码和随机初始化不变")
        for layer in self.layers:
            layer.neighbor_gat = make_graph_conv(backbone, layer.hidden_dim, layer.dropout)


class StructureOnlyGNN(nn.Module):
    """控制实验：与 PEBSAM 使用同一输入嵌入、两层隐藏宽度、残差/ELU/Dropout、分类头。

    删除整个 PE 空间分支及门控；图卷积采用 PyG 官方 GAT/GCN/GIN/SAGE 算子。
    这是“统一 PEBSAM 训练框架下的骨干-only 控制组”，并非复现四篇原论文各自的配方。
    """
    def __init__(self, in_dim, hidden_dim, num_classes, pe_dim, layer_num=2,
                 k=2, offset_num=1, temperature=0.25, dropout=0.5, backbone="gat"):
        super().__init__()
        self.embed = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [make_graph_conv(backbone, hidden_dim, dropout) for _ in range(layer_num)]
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, x, pe, edge_index, cached_indices=None, cached_weights=None):
        # pe / KNN 被明确忽略；none 模式不做 PE/KNN 预处理。
        h = self.embed(x)
        h = F.dropout(h, p=self.dropout, training=self.training)
        for layer in self.layers:
            neighbor_agg = layer(h, edge_index)
            neighbor_agg = F.dropout(neighbor_agg, p=self.dropout, training=self.training)
            h = F.elu(neighbor_agg + h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)


def train(model, data, train_mask, optimizer, loss_fn):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.katz_pe, data.edge_index, data.knn_idx, data.knn_weights)
    loss = loss_fn(out[train_mask], data.y[train_mask])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
    optimizer.step()

    pred = out[train_mask].argmax(dim=-1)
    correct = (pred == data.y[train_mask]).sum()
    train_acc = correct.float() / train_mask.sum()
    return loss.item(), train_acc.item()


@torch.no_grad()
def evaluate(model, data, mask):
    model.eval()
    out = model(data.x, data.katz_pe, data.edge_index, data.knn_idx, data.knn_weights)
    pred = out.argmax(dim=-1)
    correct = (pred[mask] == data.y[mask]).sum()
    acc = correct.float() / mask.sum()
    return acc.item()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def digest_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def tensor_digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        a = t.detach().cpu().contiguous().numpy()
        h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_name(path.name + '.tmp')
    save_csv(tmp, rows, columns); tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


@torch.no_grad()
def precise_ranked_knn(pe, k, chunk_size=128):
    """FP64直接距离，最大K一次检索；并列按节点ID。内存O(BN+NK)，无N×N常驻。"""
    p = pe.detach().cpu().double().contiguous(); n = len(p)
    if not 1 <= k < n or not torch.isfinite(p).all():
        raise ValueError('K非法或PE含非有限值')
    inds, dists = [], []
    for st in range(0, n, chunk_size):
        en = min(n, st + chunk_size)
        d = torch.cdist(p[st:en], p, compute_mode='donot_use_mm_for_euclid_dist').square()
        d[torch.arange(en-st), torch.arange(st,en)] = float('inf')
        ds, ix = torch.topk(d, k, dim=1, largest=False, sorted=True)
        # topk在边界并列时可能任意选择；只修正存在跨边界并列的行。
        cutoff = ds[:, -1:]
        tied_total = (d == cutoff).sum(1)
        tied_selected = (ds == cutoff).sum(1)
        for r in torch.nonzero(tied_total > tied_selected, as_tuple=False).flatten().tolist():
            strict = torch.nonzero(d[r] < cutoff[r,0], as_tuple=False).flatten()
            ties = torch.nonzero(d[r] == cutoff[r,0], as_tuple=False).flatten()
            ix[r] = torch.cat((strict, ties[:k-len(strict)]))
        # 先按ID稳定排序，再按距离稳定排序，保证K前缀嵌套。
        ix = ix.sort(dim=1).values
        ds = d.gather(1, ix)
        order = torch.argsort(ds, dim=1, stable=True)
        inds.append(ix.gather(1, order)); dists.append(ds.gather(1, order))
    ix, ds = torch.cat(inds), torch.cat(dists)
    assert ix.shape == (n,k) and not (ix == torch.arange(n)[:,None]).any()
    assert torch.isfinite(ds).all()
    return ix, ds


def fixed_weights(d2):
    w = F.softmax(-(d2-d2.min(dim=1,keepdim=True).values)/TEMPERATURE, dim=1).float()
    if not torch.isfinite(w).all() or not torch.allclose(w.sum(1), torch.ones(len(w)), atol=1e-6):
        raise RuntimeError('距离权重异常')
    return w


class ExperimentBank:
    def __init__(self, graph, device, cache_dir):
        self.cpu = graph  # 保留CPU图，GPU Data 共享只读特征与划分。
        self.device = device; self.cache_dir = Path(cache_dir); self.cache_dir.mkdir(parents=True,exist_ok=True)
        self.x = graph.x.to(device); self.y = graph.y.to(device); self.edges = graph.edge_index.to(device)
        self.masks = {a:getattr(graph,a).to(device) for a in ('train_mask','val_mask','test_mask')}
        self.n = int(graph.num_nodes); self.classes = int(graph.y.max())+1
        if max(K_SPACE)>=self.n or PE_DIM>=self.n: raise ValueError('节点数不足以支持K或PE维度')
        self.pe = {}; self.ranks = {}; self.geo = {}; self.data_cache = {}; self.signature_cache = {}

    def get_pe(self, typ):
        if typ not in self.pe:
            p, _ = load_or_compute_pe(self.cpu.edge_index, self.n, PE_DIM, self.cache_dir, typ)
            if p.shape != (self.n,PE_DIM) or not torch.isfinite(p).all(): raise RuntimeError('PE异常')
            self.pe[typ] = (p, tensor_digest(p))
        return self.pe[typ]

    def geometry(self, typ, k, component='full'):
        if component=='structural_only':
            key=('structural_only',)
            if key not in self.geo:
                self.geo[key]=(torch.empty(self.n,0),torch.empty(self.n,0,dtype=torch.long),torch.empty(self.n,0),None)
            return self.geo[key]
        key=(typ,k)
        if key not in self.geo:
            p, sha = self.get_pe(typ)
            if typ not in self.ranks:
                self.ranks[typ]=precise_ranked_knn(p,max(K_SPACE),KNN_CHUNK_SIZE)
            ix, d2=self.ranks[typ]; ix=ix[:,:k].contiguous(); w=fixed_weights(d2[:,:k])
            self.geo[key]=(p,ix,w,sha)
        return self.geo[key]

    def data(self, typ, k, component):
        key = ('structural_only',) if component=='structural_only' else (typ,k)
        if key not in self.data_cache:
            p,ix,w,_=self.geometry(typ,k,component)
            data=Data(x=self.x,y=self.y,edge_index=self.edges,**self.masks)
            data.katz_pe=p.to(self.device); data.knn_idx=ix.to(self.device); data.knn_weights=w.to(self.device)
            self.data_cache[key]=data
        return self.data_cache[key]

    def signature(self, typ,k,component):
        key = ('structural_only',) if component=='structural_only' else (typ,k)
        if key not in self.signature_cache:
            p,ix,w,sha=self.geometry(typ,k,component)
            self.signature_cache[key]={'pe_sha256':sha,'geometry_sha256':tensor_digest(ix,w)}
        return dict(self.signature_cache[key])


def early_stop_update(val,best,stale):
    """仅严格超过历史最佳验证准确率才清零并更新checkpoint；持平或下降均计数。"""
    if not np.isfinite(val): raise RuntimeError('验证准确率非有限值')
    if val>best: return float(val),0,True
    return best,stale+1,False


def stats(rows):
    vals=np.array([r['best_val_acc'] for r in rows]); tests=np.array([r['test_acc'] for r in rows])
    seed_means=np.array([np.mean([r['test_acc'] for r in rows if r['seed']==s]) for s in SEEDS])
    return {'mean_val_acc':float(vals.mean()),'mean_test_acc':float(tests.mean()),
            'std_test_across_seed_means':float(seed_means.std(ddof=1)) if len(seed_means)>1 else 0.,
            'std_test_across_seed_split':float(tests.std(ddof=1)),
            'mean_best_epoch':float(np.mean([r['best_epoch'] for r in rows])),
            'parameters':rows[0]['parameters'],'n_seed_split':len(rows)}


def sync_settings():
    # 主实验自检：只校验本文件配置。
    if MODEL_VARIANT not in ('none','pebsam','pebsam_speed') or GNN_BACKBONE not in ('gat','gcn','gin','graphsage'):
        raise ValueError('模型或骨干类型非法')
    if MODEL_VARIANT != 'none' and PE_TYPE not in ('katz','laplacian','ase','landmark_sp'):
        raise ValueError('PE类型非法')
    for key in ('LR_SPACE','DROPOUT_SPACE','K_SPACE','SEEDS'):
        a=globals()[key]
        if not a or len(a)!=len(set(a)): raise ValueError(f'{key}为空或重复')
    if not all(np.isfinite(v) and v>0 for v in LR_SPACE): raise ValueError('LR非法')
    if not all(0<=v<1 for v in DROPOUT_SPACE): raise ValueError('Dropout非法')
    if not all(isinstance(k,int) and k>0 for k in K_SPACE): raise ValueError('K非法')
    if (PE_DIM,OFFSET_NUM,TEMPERATURE)!=(8,1,.25): raise ValueError('固定d=8/M=1/T=.25（Speed内部d=1）')
    if min(HPO_MAX_EPOCHS,HPO_PATIENCE,HIDDEN_DIM,LAYER_NUM,KNN_CHUNK_SIZE)<1: raise ValueError('训练预算非法')
    if WEIGHT_DECAY<0: raise ValueError('weight decay非法')
    if len(SEEDS)!=5: raise ValueError('论文协议固定5个训练种子')
    if len(candidate_configs())>HPO_GRID_MAX_CONFIGS: raise ValueError('HPO网格超过上限')
    if early_stop_update(.5,.5,99) != (.5,100,False) or early_stop_update(.4,.5,99) != (.5,100,False) or early_stop_update(.6,.5,99) != (.6,0,True):
        raise RuntimeError('严格早停自检失败，禁止运行或复用缓存。')
    names=DATASETS or [DATASET_NAME]
    if len(names)!=len(set(names)) or set(names)-set(ALL_DATASETS): raise ValueError('数据集非法')
    if RUN_EFFICIENCY_BENCHMARK and (MODEL_VARIANT=='none' or GNN_BACKBONE!='gat' or PE_TYPE!='katz'):
        raise ValueError('原效率协议仅支持Actor的GAT+Katz PEBSAM/Speed')
    return names


def effective_dim():
    return 0 if MODEL_VARIANT=='none' else 1 if MODEL_VARIANT=='pebsam_speed' else PE_DIM


def candidate_configs():
    # none没有PE或K，不能做无效的5倍K搜索。
    return [dict(lr=float(l),dropout=float(p),k=k) for l,p,k in
            itertools.product(LR_SPACE,DROPOUT_SPACE,[None] if MODEL_VARIANT=='none' else K_SPACE)]


@torch.no_grad()
def rank_window_fp64(pe,k,verify=True):
    """1D exact rank-window，按(平方距离,ID)并列规则；相同坐标先分组。
    每个不同坐标仅需本组K+1、左右各K个候选。大规模重复坐标时不扫全组。
    """
    if pe.ndim!=2 or pe.shape[1]!=1: raise ValueError('Speed仅接受1维PE')
    a=pe.detach().cpu().double().numpy().reshape(-1)
    n=len(a)
    if not 1<=k<n or not np.isfinite(a).all(): raise ValueError('PE或K非法')
    ids=np.arange(n,dtype=np.int64)
    order=np.lexsort((ids,a)); coords=a[order]
    starts=np.r_[0,np.flatnonzero(coords[1:]!=coords[:-1])+1,n]
    groups=len(starts)-1
    ix=np.empty((n,k),dtype=np.int64); ds=np.empty((n,k),dtype=np.float64)
    for g in range(groups):
        lo,hi=starts[g:g+2]; center=coords[lo]
        parts=[order[lo:min(hi,lo+k+1)]]
        for direction in (-1,1):
            left=k; h=g+direction
            while left>0 and 0<=h<groups:
                st,en=starts[h:h+2]; take=min(left,en-st)
                parts.append(order[st:st+take]); left-=take; h+=direction
        c=np.concatenate(parts); d=(a[c]-center)**2
        o=np.lexsort((c,d))[:k+1]; c=c[o]; d=d[o]
        members=order[lo:hi]
        # 通常本组所有节点共用同一前缀，只有前K+1个中心需排除自身。
        ix[members]=c[:k]; ds[members]=d[:k]
        for node in c[:k]:
            if a[node]==center:
                keep=c!=node; ix[node]=c[keep][:k]; ds[node]=d[keep][:k]
    if (ix==ids[:,None]).any() or not np.isfinite(ds).all(): raise RuntimeError('Speed邻居异常')
    if verify:
        for i in np.unique(np.linspace(0,n-1,min(32,n),dtype=int)):
            d=(a-a[i])**2; d[i]=np.inf
            expected=np.lexsort((ids,d))[:k]
            if not np.array_equal(expected,ix[i]) or not np.allclose(d[expected],ds[i],rtol=1e-12,atol=0):
                raise AssertionError(f'Speed FP64暴力检索不一致，node={i}')
    return torch.from_numpy(ix),torch.from_numpy(ds)


class AlignedBank(ExperimentBank):
    """复用核心实现的CPU PE与FP32模型输入。none不调用PE；Speed只用1维检索。"""
    def __init__(self,graph,device,cache_dir):
        self.cpu=graph; self.device=device; self.cache_dir=Path(cache_dir)
        self.cache_dir.mkdir(parents=True,exist_ok=True)
        self.x=graph.x.to(device); self.y=graph.y.to(device); self.edges=graph.edge_index.to(device)
        self.masks={a:getattr(graph,a).to(device) for a in ('train_mask','val_mask','test_mask')}
        self.n=int(graph.num_nodes); self.classes=int(graph.y.max())+1
        self.dim=effective_dim(); self.pe={}; self.ranks={}; self.geo={}; self.data_cache={}; self.signature_cache={}
        if self.dim and (max(K_SPACE)>=self.n or self.dim>=self.n): raise ValueError('节点数不足')

    def get_pe(self,typ):
        if not self.dim: raise RuntimeError('none不得构造PE')
        if typ not in self.pe:
            p,_=load_or_compute_pe(self.cpu.edge_index,self.n,self.dim,self.cache_dir,typ)
            if p.shape!=(self.n,self.dim) or not torch.isfinite(p).all(): raise RuntimeError('PE异常')
            self.pe[typ]=(p,tensor_digest(p))
        return self.pe[typ]

    def geometry(self,typ,k,component='full'):
        if not self.dim:
            return super().geometry(typ,k,'structural_only')
        if self.dim!=1:
            return super().geometry(typ,k,component)
        key=(typ,k)
        if key not in self.geo:
            p,sha=self.get_pe(typ)
            if typ not in self.ranks: self.ranks[typ]=rank_window_fp64(p,max(K_SPACE),VERIFY_SPEED_KNN)
            ix,d2=self.ranks[typ]; self.geo[key]=(p,ix[:,:k].contiguous(),fixed_weights(d2[:,:k]),sha)
        return self.geo[key]


def make_model(bank,cfg):
    args=dict(in_dim=int(bank.x.shape[1]),hidden_dim=HIDDEN_DIM,num_classes=bank.classes,
              pe_dim=effective_dim(),layer_num=LAYER_NUM,k=int(cfg['k'] or 2),
              offset_num=OFFSET_NUM,temperature=TEMPERATURE,dropout=float(cfg['dropout']))
    if MODEL_VARIANT=='none': return StructureOnlyGNN(**args,backbone=GNN_BACKBONE)
    if GNN_BACKBONE=='gat': return SpatialGAT(**args)
    return SpatialGNNWithBackbone(**args,backbone=GNN_BACKBONE)


def component(): return 'structural_only' if MODEL_VARIANT=='none' else 'full'


def one_split(bank,cfg,typ,seed,split_idx,evaluate_test):
    # 训练顺序与核心实现一致；none 不构造 PE/KNN，仅用占位 K。
    set_seed(int(seed)+1000*int(split_idx))
    data=bank.data(typ,cfg['k'],component())
    model=make_model(bank,cfg).to(bank.device)
    lr=float(cfg['lr'])
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=WEIGHT_DECAY)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=HPO_MAX_EPOCHS,eta_min=min(1e-4,lr*.1))
    criterion=nn.CrossEntropyLoss(); best=-float('inf'); stale=0; best_epoch=0; best_state=None
    tr=data.train_mask[:,split_idx]; va=data.val_mask[:,split_idx]
    for epoch in range(1,HPO_MAX_EPOCHS+1):
        loss,_=train(model,data,tr,opt,criterion)
        if not np.isfinite(loss): raise RuntimeError('训练loss非有限值')
        val=evaluate(model,data,va)
        best,stale,improved=early_stop_update(val,best,stale)
        if improved:
            best_epoch=epoch
            if evaluate_test:
                best_state={name:p.detach().cpu().clone() for name,p in model.state_dict().items()}
        scheduler.step()
        if stale>=HPO_PATIENCE: break
    if best_epoch==0: raise RuntimeError('没有有效验证epoch')
    row={'seed':int(seed),'split':int(split_idx+1),'best_val_acc':float(best),
         'best_epoch':int(best_epoch),'stopped_epoch':int(epoch),
         'parameters':sum(p.numel() for p in model.parameters())}
    if evaluate_test:
        model.load_state_dict(best_state)
        row['test_acc']=float(evaluate(model,data,data.test_mask[:,split_idx]))
    return row


def cached_split(bank,root,cfg,typ,seed,split,evaluate_test):
    spec={'config':cfg,'pe_type':typ,'component':component(),'model_variant':MODEL_VARIANT,
          'backbone':GNN_BACKBONE,**bank.signature(typ,cfg['k'],component())}
    key=digest_json(spec)[:20]
    path=root/('formal_splits' if evaluate_test else 'validation_splits')/key/f'seed_{seed}_split_{split+1:02d}.json'
    identity={'spec':spec,'seed':int(seed),'split':int(split+1),'evaluate_test':bool(evaluate_test)}
    if HPO_RESUME and path.is_file():
        saved=read_json(path)
        if saved.get('identity')!=identity: raise RuntimeError(f'缓存身份不一致: {path}')
        row=saved['result']
        if row['seed']!=seed or row['split']!=split+1 or ('test_acc' in row)!=evaluate_test:
            raise RuntimeError(f'缓存划分不一致: {path}')
        return row
    row=one_split(bank,cfg,typ,seed,split,evaluate_test)
    write_json(path,{'identity':identity,'result':row})
    return row


def select_best(rows):
    expected=candidate_configs(); keys=('lr','dropout','k')
    by_key={tuple(r[k] for k in keys):r for r in rows}
    if len(rows)!=len(expected) or set(by_key)!={tuple(c[k] for k in keys) for c in expected}:
        raise RuntimeError('HPO候选不全或重复')
    if not all(np.isfinite(r['mean_val_acc']) and 0<=r['mean_val_acc']<=1 for r in rows): raise ValueError('验证成绩异常')
    best=max((by_key[tuple(c[k] for k in keys)] for c in expected),key=lambda r:r['mean_val_acc'])
    return {'joint_best':{k:best[k] for k in keys},'joint_best_mean_val_acc':best['mean_val_acc']}


def run_hpo(bank,root,typ):
    rows=[]; splits=[]; candidates=candidate_configs()
    for i,cfg in enumerate(candidates,1):
        results=[cached_split(bank,root,cfg,typ,SEEDS[0],s,False) for s in range(10)]
        vals=[r['best_val_acc'] for r in results]
        rows.append({**cfg,'mean_val_acc':float(np.mean(vals)), 'std_val_across_splits':float(np.std(vals,ddof=1))})
        splits.extend({**cfg,**r} for r in results)
        write_csv(root/'hpo_summary.csv',rows)
        print(f'[HPO {i}/{len(candidates)}] {cfg} val={np.mean(vals)*100:.4f}%',flush=True)
    write_csv(root/'hpo_splits.csv',splits)
    selected=select_best(rows); write_json(root/'selected_configs.json',{'hpo_rows':rows,**selected})
    return selected


def main_protocol(name,graph_sha,device,bank,typ):
    import torch_geometric
    import scipy
    import sklearn
    source=Path(__file__).read_text(encoding='utf-8').split('# ==================== 以下为实现 ====================',1)[1]
    return {'version':'backbone-speed-aligned-v2-strict','implementation_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'dataset':name,'graph_sha256':graph_sha,
            'variant':MODEL_VARIANT,'backbone':GNN_BACKBONE,'pe_type':typ,'pe_dim':effective_dim(),
            'pe_sha256':bank.get_pe(typ)[1] if effective_dim() else None,
            'lr_space':LR_SPACE,'dropout_space':DROPOUT_SPACE,'k_space':K_SPACE if effective_dim() else None,
            'temperature':TEMPERATURE if effective_dim() else None,'weight_decay':WEIGHT_DECAY,'hidden_dim':HIDDEN_DIM,
            'layers':LAYER_NUM,'offset_num':OFFSET_NUM,'epochs':HPO_MAX_EPOCHS,'patience':HPO_PATIENCE,'seeds':SEEDS,
            'optimizer':'adam','scheduler':'cosine','eta_min':'min(1e-4,lr*.1)','gradient_clip':.5,'transform':TRANSFORM_NAME,
            'force_webkb_splits':FORCE_GEOM_GCN_WEBKB_SPLITS,'pe_cache_version':PE_CACHE_VERSION,'knn_chunk_size':KNN_CHUNK_SIZE,
            'knn_method':knn_method(),'early_stop':STRICT_EARLY_STOP,
            'torch':str(torch.__version__),'numpy':str(np.__version__),'pyg':str(torch_geometric.__version__),
            'scipy':str(scipy.__version__),'sklearn':str(sklearn.__version__),'device':str(device),
            'hardware':torch.cuda.get_device_name(device) if device.type=='cuda' else platform.machine()}


def knn_method():
    return 'none' if MODEL_VARIANT=='none' else 'rank_window_fp64_id_ties' if MODEL_VARIANT=='pebsam_speed' else 'fp64_direct_nested_topk_id_ties'


def write_formal_summary(root,name,cfg,selected,rows,protocol,bank,typ):
    summary_stats=stats(rows)
    per_seed=[]
    for s in SEEDS:
        scores=[r['test_acc'] for r in rows if r['seed']==s]
        if len(scores)!=10: raise RuntimeError('正式划分数不等于10')
        per_seed.append({'seed':s,'split_mean_test_acc':float(np.mean(scores)),'split_std_test_acc':float(np.std(scores,ddof=1))})
    summary={'dataset':name,'pe_type':typ,'model_variant':MODEL_VARIANT,'gnn_backbone':GNN_BACKBONE,
             'knn_search_method':knn_method(),'pe_dimension':effective_dim(),'transform':TRANSFORM_NAME,
             'official_splits':10,'five_seeds':SEEDS,'selected_hyperparameters':cfg,
             'seed1_mean_validation_accuracy':selected['joint_best_mean_val_acc'],
             'selection_protocol':'independent model/dataset validation grid',
             'final_accuracy':summary_stats['mean_test_acc'],'sample_std_across_5_seed_means':summary_stats['std_test_across_seed_means'],
             'sample_std_across_50_split_seed_results':summary_stats['std_test_across_seed_split'],
             'parameter_count_registered_total':summary_stats['parameters'],'parameter_count_registered_trainable':summary_stats['parameters'],
             'parameter_count_thousands':summary_stats['parameters']/1000,'pe_used':bool(effective_dim()),
             'graph_mode':'undirected',
             'early_stop':protocol['early_stop'],'baseline_note':'Shared residual/ELU scaffold; independently tuned' if MODEL_VARIANT=='none' else None,
             **summary_stats}
    write_csv(root/'all_50_results.csv',[{**cfg,**r} for r in rows]); write_csv(root/'per_seed_summary.csv',per_seed)
    write_csv(root/'full_summary.csv',[{'group':'full_katz' if typ=='katz' else 'full',**cfg,**summary_stats}])
    write_json(root/'final_summary.json',summary)
    print(f"[正式结果] {name} {GNN_BACKBONE}+{MODEL_VARIANT}: {summary['final_accuracy']*100:.2f} ± {summary['sample_std_across_5_seed_means']*100:.2f}%",flush=True)
    return summary


def maybe_save_tsne(pe, y, edge_index, result_dir):
    if not SAVE_TSNE:
        return
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    p = pe.detach().cpu().clone()
    e, _ = remove_self_loops(edge_index.detach().cpu())
    degree_all = torch.bincount(e[0], minlength=p.shape[0])
    is_isolated = degree_all == 0
    if is_isolated.any():
        # 只修改可视化副本；不修改真实用于 KNN 与训练的 PE。
        generator = torch.Generator(device='cpu').manual_seed(42)
        p[is_isolated] += 1e-3 * torch.randn(
            p[is_isolated].shape, generator=generator)
    embedding = TSNE(n_components=2, perplexity=min(30, p.shape[0] - 1),
                     random_state=42,
                     init='random' if p.shape[1] == 1 else 'pca',
                     learning_rate='auto').fit_transform(p.numpy())
    plt.figure(figsize=(9,7))
    scatter = plt.scatter(embedding[:,0], embedding[:,1], c=y.detach().cpu().numpy(),
                          cmap='tab10', s=10, alpha=0.7)
    plt.colorbar(scatter, label='Class')
    plt.title(f'{PE_TYPE} PE t-SNE ({DATASET_NAME})')
    plt.xlabel('t-SNE 1'); plt.ylabel('t-SNE 2')
    outfile = result_dir / f'{PE_TYPE}_pe_tsne_{DATASET_NAME}.pdf'
    plt.savefig(outfile, bbox_inches='tight')
    plt.close()
    print(f'[t-SNE] 只修改副本，已保存 {outfile}')


def _synchronize_if_cuda(device):
    """GPU CUDA 内核异步执行；计时前后同步确保可靠。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _seconds_to_ms_statistics(times):
    values = np.asarray(times, dtype=np.float64) * 1000.0
    if values.size == 0:
        raise ValueError("计时列表不能为空")
    return {
        "mean_ms": float(values.mean()),
        "std_ms": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "median_ms": float(np.median(values)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
        "num_repeats": int(values.size),
    }


def benchmark_actor_efficiency(data, result_dir, device, model_params, preprocess_times, config, config_source):
    """只计时 Katz PEBSAM/PEBSAM-Speed 在 Actor 的全图训练步骤和无梯度前向；不计验证和磁盘 I/O。

    与准确率实验共享相同图、输入特征、PE、静态 KNN 与模型架构。
    只产生 profile，不更改已经存储在 data 上的特征/PE/邻居。
    """
    if PE_TYPE != "katz":
        raise ValueError("效率测试只支持 PE_TYPE=katz")
    if DATASET_NAME.lower() != EFFICIENCY_ONLY_DATASET:
        print(f"[效率] 当前数据集 {DATASET_NAME} 不是 Actor，跳过效率实验。")
        return None
    if not (0 <= EFFICIENCY_SPLIT_INDEX < data.train_mask.shape[1]):
        raise ValueError("EFFICIENCY_SPLIT_INDEX 超出官方划分范围")
    if not (EFFICIENCY_TRAIN_STEPS > 0 and EFFICIENCY_INFERENCE_STEPS > 0):
        raise ValueError("效率测量步骤数必须大于零")

    set_seed(EFFICIENCY_SEED)
    model = SpatialGAT(
        in_dim=data.num_features,
        num_classes=int(data.y.max().item()) + 1,
        pe_dim=model_params["pe_dim"],
        hidden_dim=model_params["hidden_dim"],
        layer_num=model_params["layer_num"],
        k=model_params["k"],
        offset_num=model_params["offset_num"],
        temperature=model_params["temperature"],
        dropout=config["dropout"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                  weight_decay=model_params["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    train_mask = data.train_mask[:, EFFICIENCY_SPLIT_INDEX]
    if not bool(train_mask.any()):
        raise ValueError("效率划分的训练掩码为空")

    all_params = int(sum(p.numel() for p in model.parameters()))
    registered_trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    if device.type == "cuda":
        _synchronize_if_cuda(device)
        torch.cuda.empty_cache()  # 不改变实际 allocated 张量

    def training_step():
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(data.x, data.katz_pe, data.edge_index, data.knn_idx, data.knn_weights)
        loss = criterion(output[train_mask], data.y[train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        # 此处不读取 loss.item()，避免额外 GPU -> CPU 同步。

    print("\n" + "="*65)
    print(f"[效率] Actor，{MODEL_VARIANT}，完整全图训练步骤 / 全图推理")
    print(f"[效率] LR={config['lr']}, Dropout={config['dropout']}，来源={config_source}")
    print(f"[效率] 预热={EFFICIENCY_WARMUP_STEPS}，训练计时={EFFICIENCY_TRAIN_STEPS}，推理计时={EFFICIENCY_INFERENCE_STEPS}")
    for _ in range(EFFICIENCY_WARMUP_STEPS):
        training_step()
    _synchronize_if_cuda(device)
    grad_materialized_params = int(sum(p.numel() for p in model.parameters() if p.grad is not None))
    nonzero_grad_elements_last_warmup = int(sum(
        torch.count_nonzero(p.grad).item() for p in model.parameters() if p.grad is not None))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        _synchronize_if_cuda(device)
        train_baseline_bytes = int(torch.cuda.memory_allocated(device))
    else:
        train_baseline_bytes = None

    training_times = []
    for _ in range(EFFICIENCY_TRAIN_STEPS):
        _synchronize_if_cuda(device)
        st = time.perf_counter()
        training_step()
        _synchronize_if_cuda(device)
        training_times.append(time.perf_counter() - st)
    if device.type == "cuda":
        train_peak_bytes = int(torch.cuda.max_memory_allocated(device))
    else:
        train_peak_bytes = None

    # 推理测量必须先清理 Adam 优化器状态和上次训练产生的梯度，
    # 否则会人为抬高推理峰值显存。
    model.zero_grad(set_to_none=True)
    del optimizer
    gc.collect()
    if device.type == "cuda":
        _synchronize_if_cuda(device)
        torch.cuda.empty_cache()

    model.eval()
    with torch.inference_mode():
        for _ in range(EFFICIENCY_WARMUP_STEPS):
            _ = model(data.x, data.katz_pe, data.edge_index, data.knn_idx, data.knn_weights)
        if EFFICIENCY_WARMUP_STEPS > 0:
            del _  # 避免预热的输出张量占用推理显存基线
        _synchronize_if_cuda(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            infer_baseline_bytes = int(torch.cuda.memory_allocated(device))
        else:
            infer_baseline_bytes = None
        inference_times = []
        for _ in range(EFFICIENCY_INFERENCE_STEPS):
            _synchronize_if_cuda(device)
            st = time.perf_counter()
            out = model(data.x, data.katz_pe, data.edge_index, data.knn_idx, data.knn_weights)
            _synchronize_if_cuda(device)
            inference_times.append(time.perf_counter() - st)
            del out
        infer_peak_bytes = (int(torch.cuda.max_memory_allocated(device))
                            if device.type == "cuda" else None)

    def mib(nbytes):
        return float(nbytes / (1024**2)) if nbytes is not None else None

    device_label = (torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "CPU")
    summary = {
        "dataset": DATASET_NAME,
        "model": ("PEBSAM-Speed (SpatialGAT), M=1, 1D exact Rank-Window KNN"
                  if MODEL_VARIANT == "pebsam_speed"
                  else "PEBSAM (SpatialGAT), M=1, fixed PE-KNN"),
        "model_variant": MODEL_VARIANT,
        "knn_search_method": knn_method(),
        "device": str(device),
        "hardware": device_label,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cpu_threads": int(torch.get_num_threads()),
        "num_nodes": int(data.num_nodes),
        "num_directed_edge_entries_in_undirected_graph": int(data.edge_index.shape[1]),
        "input_feature_dim": int(data.num_features),
        "train_split_index_one_based": int(EFFICIENCY_SPLIT_INDEX+1),
        "transform_name": TRANSFORM_NAME,
        "pe_type": PE_TYPE,
        "configuration": {**config, **model_params},
        "configuration_source": config_source,
        "parameter_count_registered_total": all_params,
        "parameter_count_registered_trainable": registered_trainable_params,
        "parameter_elements_with_materialized_grad": grad_materialized_params,
        "nonzero_gradient_elements_last_warmup": nonzero_grad_elements_last_warmup,
        "parameters_note": "For M=1, cross-offset query/key linear layers remain registered and their task gradients are mathematically zero (but PyTorch may materialize zero grad tensors and Adam coupled weight decay can still update them). Params(K) counts all registered model parameters; gradient-element counts are diagnostics, not an alternative Params metric.",
        "training_step_full_graph": _seconds_to_ms_statistics(training_times),
        "inference_full_graph_forward": _seconds_to_ms_statistics(inference_times),
        "train_peak_cuda_allocated_mib": mib(train_peak_bytes),
        "train_baseline_cuda_allocated_mib": mib(train_baseline_bytes),
        "inference_peak_cuda_allocated_mib": mib(infer_peak_bytes),
        "inference_baseline_cuda_allocated_mib": mib(infer_baseline_bytes),
        "cuda_peak_note": "torch.cuda.max_memory_allocated, including already allocated model/data tensors; null on CPU; excludes SciPy/CPU memory.",
        "preprocessing_wall_clock_seconds": preprocess_times,
        "timing_protocol": "Full graph, one optimizer step including zero_grad/forward/loss/backward/gradient clip/Adam step, excluding validation and scheduler; inference is eval+inference_mode forward; CUDA synchronized; warm-up excluded.",
    }
    out_json = result_dir / "efficiency_actor.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    csv_path = result_dir / "efficiency_actor_table.csv"
    save_csv(csv_path, [{"dataset": DATASET_NAME,
                         "model": summary["model"],
                         "params_K": all_params / 1000,
                         "nonzero_grad_elements_last_warmup": nonzero_grad_elements_last_warmup,
                         "train_ms_per_step": summary["training_step_full_graph"]["mean_ms"],
                         "infer_ms_full_graph": summary["inference_full_graph_forward"]["mean_ms"],
                         "train_peak_gpu_mib": summary["train_peak_cuda_allocated_mib"],
                         "infer_peak_gpu_mib": summary["inference_peak_cuda_allocated_mib"],
                         "katz_fresh_compute_s": preprocess_times["katz_fresh_compute_s"],
                         "katz_cache_access_s": preprocess_times["katz_access_s"],
                         "knn_build_s": preprocess_times["knn_build_s"],
                         "total_cold_preprocess_s": preprocess_times["total_cold_katz_and_knn_s"],
                         "config_source": config_source}],
             ["dataset", "model", "params_K", "nonzero_grad_elements_last_warmup", "train_ms_per_step",
              "infer_ms_full_graph", "train_peak_gpu_mib", "infer_peak_gpu_mib",
              "katz_fresh_compute_s", "katz_cache_access_s", "knn_build_s",
              "total_cold_preprocess_s", "config_source"])
    print(f"[效率] Params: {all_params:,} registered；预热最后一步非零梯度元素: {nonzero_grad_elements_last_warmup:,}")
    print(f"[效率] 训练步骤: {summary['training_step_full_graph']['mean_ms']:.3f} ms/step")
    print(f"[效率] 推理全图: {summary['inference_full_graph_forward']['mean_ms']:.3f} ms/forward")
    print(f"[效率] Katz 冷启动: {preprocess_times['katz_fresh_compute_s']} s；"
          f"{preprocess_times['knn_search_method']} KNN: {preprocess_times['knn_build_s']:.4f} s")
    print(f"[效率] 训练显存峰值: {summary['train_peak_cuda_allocated_mib']} MiB (CPU 为 null)")
    print(f"[效率] 保存文件: {out_json} / {csv_path}")
    print("="*65 + "\n")
    del model
    return summary


def run_efficiency(bank,root,typ,cfg,config_source):
    # 只测选中的K；不是HPO期间为所有K预构建max(K)的耗时。
    # 计时KNN不包含验证用的暴力抽查；抽查单独执行。
    k=int(cfg['k']); graph=bank.cpu; device=bank.device; dim=effective_dim()
    if not 1<=k<bank.n: raise ValueError('效率K非法')
    fingerprint=_graph_fingerprint(graph.edge_index,bank.n,dim,1.0)
    cache_path=bank.cache_dir/f'katz_pe_{fingerprint[:20]}.npy'
    existed=cache_path.is_file() and KATZ_DISK_CACHE
    st=time.perf_counter()
    pe,_=load_or_compute_pe(graph.edge_index,bank.n,dim,bank.cache_dir,typ)
    access=time.perf_counter()-st
    if existed:
        fresh=None
        if EFFICIENCY_MEASURE_COLD_KATZ_WHEN_CACHED:
            st=time.perf_counter(); cold=compute_katz_pe(graph.edge_index,bank.n,dim)
            fresh=time.perf_counter()-st
            if cold.shape!=pe.shape: raise RuntimeError('冷启动PE维度异常')
            del cold
    else: fresh=access
    st=time.perf_counter()
    ix,d2=rank_window_fp64(pe,k,False) if dim==1 else precise_ranked_knn(pe,k,KNN_CHUNK_SIZE)
    w=fixed_weights(d2); knn_s=time.perf_counter()-st
    if dim==1 and VERIFY_SPEED_KNN:
        vx,vd=rank_window_fp64(pe,k,True)
        if not torch.equal(vx,ix) or not torch.equal(vd,d2): raise RuntimeError('Speed测时KNN不一致')
        del vx,vd
    # 验证计时采用的邻域与正式训练同一个K的前缀完全一致（仅一次，计时之外）。
    if k in K_SPACE:
        pp,expected_i,expected_w,_=bank.geometry(typ,k,'full')
        if not torch.equal(pe,pp) or not torch.equal(ix,expected_i) or not torch.equal(w,expected_w):
            raise RuntimeError('效率KNN与正式模型邻域不一致')
        bank.geo.clear(); bank.ranks.clear()
        del pp,expected_i,expected_w
    prep={'knn_search_method':knn_method(),'katz_cache_was_present':existed,'katz_access_s':access,
          'katz_fresh_compute_s':fresh,'knn_build_s':knn_s,'total_cold_katz_and_knn_s':None if fresh is None else fresh+knn_s,
          'definition':'CPU Katz and selected-K FP64 KNN + FP64 softmax; verification excluded; FP32 model inputs.'}
    data=Data(x=bank.x,y=bank.y,edge_index=bank.edges,**bank.masks)
    data.katz_pe=pe.to(device); data.knn_idx=ix.to(device); data.knn_weights=w.to(device)
    # 使用独立效率子目录，手动fallback与正式配置不互相覆盖。
    eff_identity={'config':cfg,'source':config_source,'seed':EFFICIENCY_SEED,'split':EFFICIENCY_SPLIT_INDEX,
                  'warmup':EFFICIENCY_WARMUP_STEPS,'train_steps':EFFICIENCY_TRAIN_STEPS,'infer_steps':EFFICIENCY_INFERENCE_STEPS,
                  'cold_when_cached':EFFICIENCY_MEASURE_COLD_KATZ_WHEN_CACHED}
    out=root/'efficiency'/digest_json(eff_identity)[:20]; out.mkdir(parents=True,exist_ok=True)
    write_json(out/'timing_protocol.json',eff_identity)
    return benchmark_actor_efficiency(data,out,device,
        {'hidden_dim':HIDDEN_DIM,'pe_dim':dim,'layer_num':LAYER_NUM,'k':k,'offset_num':OFFSET_NUM,
         'temperature':TEMPERATURE,'weight_decay':WEIGHT_DECAY},prep,cfg,config_source)


def load_selected(root):
    path=root/'selected_configs.json'
    if not path.is_file(): raise FileNotFoundError(f'先完成同协议HPO: {path}')
    saved=read_json(path)
    if not all(np.isfinite(r['mean_val_acc']) and 0<=r['mean_val_acc']<=1 for r in saved['hpo_rows']):
        raise RuntimeError('已保存验证成绩非法')
    selected=select_best(saved['hpo_rows'])
    if any(saved.get(k)!=v for k,v in selected.items()): raise RuntimeError('已保存选参记录不一致')
    return selected


def implementation_sha():
    # 与 main_protocol 相同的实现区指纹；仅用于隔离PE缓存，不参与选参。
    src=Path(__file__).read_text(encoding='utf-8').split('# ==================== 以下为实现 ====================',1)[1]
    return hashlib.sha256(src.encode()).hexdigest()


def run_dataset(name):
    global DATASET_NAME
    DATASET_NAME=name  # 保留原效率/TSNE函数接口；批量运行依次更新
    graph=load_dataset(name); normalize_masks(graph)
    graph_sha=tensor_digest(graph.x,graph.y,graph.edge_index,graph.train_mask,graph.val_mask,graph.test_mask)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    typ=PE_TYPE if MODEL_VARIANT!='none' else 'not_used'
    base=Path(__file__).resolve().parent/OUTPUT_FOLDER/name/GNN_BACKBONE/MODEL_VARIANT/f'pe_{typ}'
    # 同图/同PE维度复用PE张量；1D有独立文件，none不计算PE。
    cache=Path(__file__).resolve().parent/OUTPUT_FOLDER/name/'pe_cache'/digest_json({'graph':graph_sha,'pe_version':PE_CACHE_VERSION,'implementation':implementation_sha()})[:20]
    bank=AlignedBank(graph,device,cache); protocol=main_protocol(name,graph_sha,device,bank,typ)
    root=base/f'run_{digest_json(protocol)[:20]}'
    write_json(root/'protocol.json',protocol)
    print(f'[输出] {root}',flush=True)
    selected=None
    if RUN_TRAINING:
        if HPO_ENABLED:
            if HPO_RESUME and (root/'selected_configs.json').is_file(): selected=load_selected(root)
            else: selected=run_hpo(bank,root,typ)
        else: selected=load_selected(root)
        cfg=selected['joint_best']; print(f'[选参] {cfg}',flush=True)
        if HPO_RUN_FINAL_FIVE_SEEDS:
            rows=[]
            for s in SEEDS:
                group=[cached_split(bank,root,cfg,typ,s,j,True) for j in range(10)]
                rows.extend(group); print(f'[正式] seed={s}, test={np.mean([r["test_acc"] for r in group])*100:.4f}%',flush=True)
            write_formal_summary(root,name,cfg,selected,rows,protocol,bank,typ)
            if effective_dim():
                # 诊断只在正式选参之后，不参与HPO；同时保存实际PE与邻居指纹。
                p,ix,w,sha=bank.geometry(typ,cfg['k'],'full')
                if SAVE_GRAPH_DIAGNOSTICS:
                    diag=compute_graph_diagnostics(graph.edge_index,graph.y,ix,w)
                    diag={k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in diag.items()}
                    write_json(root/'graph_diagnostics.json',{**diag,'pe_type':typ,'pe_sha256':sha,
                                   'geometry_sha256':tensor_digest(ix,w),'temperature':TEMPERATURE,'knn_search_method':knn_method()})
                if SAVE_TSNE: maybe_save_tsne(p,graph.y,graph.edge_index,root)
    elif (root/'selected_configs.json').is_file():
        selected=load_selected(root)
    if RUN_EFFICIENCY_BENCHMARK and name==EFFICIENCY_ONLY_DATASET:
        # 独立于训练；使用新协议最优K，绝不读取旧版固定K=2的final_summary。
        if EFFICIENCY_USE_TUNED_HPARAMS and selected is not None:
            eff_cfg=dict(selected['joint_best']); config_source='same_protocol_validation_selected'
        else:
            eff_cfg={'lr':EFFICIENCY_FALLBACK_LR,'dropout':EFFICIENCY_FALLBACK_DROPOUT,'k':EFFICIENCY_FALLBACK_K}
            config_source='fallback_not_for_final_comparison'
            print('[效率] 使用手动参数，论文正式效率表应使用同协议HPO结果。')
        # 释放所有HPO几何GPU缓存，避免将5组K的常驻张量计入单模型显存。
        bank.data_cache.clear(); bank.geo.clear(); bank.ranks.clear()
        if 'rows' in locals(): del rows
        gc.collect()
        if device.type=='cuda': torch.cuda.empty_cache()
        run_efficiency(bank,root,typ,eff_cfg,config_source)
    elif not RUN_TRAINING and effective_dim() and SAVE_GRAPH_DIAGNOSTICS:
        k=selected['joint_best']['k'] if selected is not None else EFFICIENCY_FALLBACK_K
        p,ix,w,sha=bank.geometry(typ,k,'full')
        diag=compute_graph_diagnostics(graph.edge_index,graph.y,ix,w)
        diag={k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in diag.items()}
        write_json(root/'diagnostic_only.json',{**diag,'pe_sha256':sha,'selection_source':'selected' if selected else 'manual_fallback','temperature':TEMPERATURE})
        if SAVE_TSNE: maybe_save_tsne(p,graph.y,graph.edge_index,root)
    return root


def main():
    names=sync_settings()
    for name in names:
        run_dataset(name); gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()


if __name__=='__main__':
    main()
