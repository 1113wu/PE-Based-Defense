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


# ==================== PyCharm 一键运行配置 ====================
# 可选: actor, cora, citeseer, pubmed, texas, wisconsin, cornell,
#       chameleon_filtered, squirrel_filtered
DATASET_NAME = "cora"
# 位置编码选择："katz" / "laplacian" / "ase" / "landmark_sp"
PE_TYPE = "katz"
# MODEL_VARIANT: none=纯图骨干；pebsam=8维PE；pebsam_speed=1维PE+Rank-Window KNN
MODEL_VARIANT = "pebsam"  # "none" / "pebsam" / "pebsam_speed"
# 图结构骨干；默认为 gat，旧 PEBSAM-GAT 和 Speed-GAT 完全沿用原始类
GNN_BACKBONE = "gat"       # "gat" / "gcn" / "gin" / "graphsage"
# 安全保护：如果旧 GAT+PEBSAM(/Speed) 已有 final_summary.json，禁止再次运行覆盖。
# 如确实需要重新训练已完成的旧配置，手动改为 False。
PROTECT_COMPLETED_LEGACY_RESULTS = True
# none = 纯骨干：无 PE、无 KNN、无 FiLM/门控/空间分支。
# PEBSAM-Speed 的“1维”仅指 PE 维度；所有模型隐藏特征维度仍为64。
# 验证 Speed KNN 与逐行暴力检索的最小距离一致（只检验最多32个节点，非N×N）
VERIFY_SPEED_KNN = True
# 每种编码统一标准化、固定图与划分；LSP 锚点使用确定性贪心策略
PE_CACHE_VERSION = "multi-pe-v2-component-laplacian"
TRANSFORM_NAME = "none"     # "none" 或 "normalize_features"；跨方法比较必须统一
FORCE_GEOM_GCN_WEBKB_SPLITS = False  # False: 验证内置10组划分，不合格则回退官方NPZ；True: 强制覆盖
KNN_CHUNK_SIZE = 128         # Pubmed 使用分块 KNN，避免 N×N 矩阵，PEBSAM: all datasets use chunked KNN
KATZ_DISK_CACHE = True       # 缓存至磁盘，跨种子/重复运行复用相同 PE；按图指纹校验
RUN_TRAINING = True          # False: 仅计算并打印三项指标，不训练
SAVE_TSNE = False          # 可选：生成当前 PE 的 t-SNE；1D PE 自动采用随机初始化
LR_SPACE = [0.001, 0.005, 0.01]
DROPOUT_SPACE = [0.3, 0.5, 0.7]
#LR_SPACE = [ 0.001, 0.005, 0.01, 0.02,0.03]
#DROPOUT_SPACE = [0.3, 0.5, 0.7, 0.8]
#LR_SPACE = [ 0.02]
#DROPOUT_SPACE = [ 0.8]
SEEDS = [12346, 12347, 12348, 12349, 12350]

# ===== 效率实验（仅 Actor；不影响其他 8 个数据集） =====
# 当前默认 RUN_TRAINING=False 时，只做诊断 + Actor 效率测量，不跑 5 种子。
# 正式跑 5 种子时，改 RUN_TRAINING=True；如果不想重复测效率，可关掉此开关。
RUN_EFFICIENCY_BENCHMARK = False  # 仅 PE_TYPE="katz" 且 Actor 时有效
EFFICIENCY_ONLY_DATASET = "actor"
EFFICIENCY_SPLIT_INDEX = 0       # 只用第 1 组官方划分测训练步骤，0-based
EFFICIENCY_SEED = 20261023      # 单独的计时种子，不参与成绩统计
EFFICIENCY_WARMUP_STEPS = 10     # GPU/CPU 预热，不计入均值
EFFICIENCY_TRAIN_STEPS = 30      # 正式记录 30 次全图优化步骤
EFFICIENCY_INFERENCE_STEPS = 50  # 正式记录 50 次全图推理
# 如果同一数据集已有 final_summary.json，优先使用 Seed1 调出的最终参数。
# 若尚未搜索，则使用下面的配置做“预估”计时，结果会明确标记为 fallback。
EFFICIENCY_USE_TUNED_HPARAMS = True
EFFICIENCY_FALLBACK_LR = 0.005
EFFICIENCY_FALLBACK_DROPOUT = 0.5
# 如命中 Katz 缓存，是否额外重新求解一次（仅测冷启动耗时，丢弃新算的 PE）。
# 关闭时冷启动 Katz 时间记为 null，不会把读取缓存误认为计算 Katz 的时间。
EFFICIENCY_MEASURE_COLD_KATZ_WHEN_CACHED = True
# ============================================================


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


def build_fixed_knn(pe_cpu, k, chunk_size=128, temperature=0.25):
    """无偏移 PEBSAM: 分块精确 KNN；先排除自身，结果只计算一次。"""
    p = pe_cpu.detach().float().cpu().contiguous()
    n = p.shape[0]
    if not (1 <= k < n):
        raise ValueError(f"K={k} 需要满足 1<=K<N={n}")
    out_idx, out_w = [], []
    with torch.no_grad():
        for st in range(0, n, chunk_size):
            en = min(n, st + chunk_size)
            dist = torch.cdist(p[st:en], p).square()
            row = torch.arange(en-st)
            dist[row, torch.arange(st,en)] = float('inf')
            ds, ix = torch.topk(dist, k=k, dim=-1, largest=False)
            weights = F.softmax(-(ds-ds.min(dim=-1,keepdim=True).values)/temperature, dim=-1)
            out_idx.append(ix)
            out_w.append(weights)
    idx, weights = torch.cat(out_idx), torch.cat(out_w)
    assert not (idx == torch.arange(n)[:,None]).any(), "空间 KNN 不允许自身节点"
    return idx, weights


def build_exact_knn_1d_rank_window(pe_cpu, k, temperature=0.25,
                                   verify=True, max_verify_nodes=32):
    """PEBSAM-Speed：一维精确 KNN，无需 N×N 距离矩阵。

    1) 按 (PE值, 节点ID) 确定性排序，O(N log N)。
    2) 对每个节点只收集排序位置两侧最多 K 个节点（至多 2K 个候选）。
    3) 按 (平方距离, 节点ID) 选 K 个，O(N K log K)，峰值 O(NK)。

    一维空间里，任一侧第 K+1 个及更远的节点，不可能比该侧前 K 个
    更接近查询点。因此左右各 K 个构成精确 Top-K 的充分候选集合。
    相同坐标可以产生不同但等距离的合法 Top-K；所有并列决策是确定性的。
    """
    values_tensor = pe_cpu.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if values_tensor.ndim != 2 or values_tensor.shape[1] != 1:
        raise ValueError(f"Rank-Window 只适用于 [N,1] PE，得到 {tuple(values_tensor.shape)}")
    if temperature <= 0:
        raise ValueError("temperature 必须大于0")
    coords = values_tensor.numpy().reshape(-1).astype(np.float64, copy=False)
    n = int(coords.size)
    if not (1 <= k < n):
        raise ValueError(f"K 应满足 1 <= K < N，得到 K={k}, N={n}")
    if not np.isfinite(coords).all():
        raise ValueError("一维 PE 包含 NaN/Inf")

    node_ids = np.arange(n, dtype=np.int64)
    # lexsort 最后一个 key 为主键；主键为 PE 值，次键为原节点 ID。
    sorted_nodes = np.lexsort((node_ids, coords))
    ranks = np.empty(n, dtype=np.int64)
    ranks[sorted_nodes] = np.arange(n, dtype=np.int64)

    # 每个节点只建立 2K 个候选槽，不创建 NxN 张量。
    candidates = np.full((n, 2 * k), -1, dtype=np.int64)
    for offset in range(1, k + 1):
        left_ranks = ranks - offset
        valid_left = left_ranks >= 0
        candidates[valid_left, 2 * (offset - 1)] = sorted_nodes[left_ranks[valid_left]]

        right_ranks = ranks + offset
        valid_right = right_ranks < n
        candidates[valid_right, 2 * (offset - 1) + 1] = sorted_nodes[right_ranks[valid_right]]

    valid = candidates >= 0
    safe_candidates = np.where(valid, candidates, 0)
    squared_distances = (coords[safe_candidates] - coords[:, None]) ** 2
    squared_distances[~valid] = np.inf
    # 若距离相等，候选节点 ID 小者优先（以保证重复运行结果一致）。
    priority_ids = np.where(valid, candidates, n)
    permutations = np.lexsort((priority_ids, squared_distances), axis=1)
    selected = np.take_along_axis(candidates, permutations[:, :k], axis=1)
    selected_d2 = np.take_along_axis(squared_distances, permutations[:, :k], axis=1)
    if (selected < 0).any() or (selected == node_ids[:, None]).any():
        raise AssertionError("Rank-Window 的 Top-K 存在无效节点或自身节点")
    if not np.isfinite(selected_d2).all():
        raise RuntimeError("Rank-Window 选出的距离包含 Inf/NaN")

    # 保持与原 build_fixed_knn 相同的中心化距离 Softmax 计算方式。
    dist = torch.from_numpy(selected_d2.astype(np.float32))
    weights = F.softmax(-(dist - dist.min(dim=-1, keepdim=True).values)
                        / temperature, dim=-1)
    indices = torch.from_numpy(np.ascontiguousarray(selected)).long()

    if verify:
        sample_nodes = np.unique(np.linspace(0, n - 1, min(n, max_verify_nodes), dtype=int))
        for node in sample_nodes:
            brute_dist = (coords - coords[node]) ** 2
            brute_dist[node] = np.inf
            # 不要求等距节点 ID 相同，只要求 K 个真实最近距离相同。
            expected = np.sort(np.partition(brute_dist, k - 1)[:k])
            measured = np.sort(selected_d2[node])
            if not np.allclose(measured, expected, atol=1e-9, rtol=1e-8):
                raise AssertionError(
                    f"Rank-Window 精确性检查失败：node={node}, "
                    f"expected={expected}, actual={measured}")
    print(f"[Speed 1D-KNN] N={n}, K={k}, 唯一坐标数={np.unique(coords).size}；"
          "使用确定性排序 + 2K Rank-Window 候选，不构造 N×N 距离矩阵")
    return indices, weights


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
            print(f"Warning: solve failed for alpha[{i}]={alpha:.4e}, using zeros. Error: {e}")
            x = np.zeros(num_nodes, dtype=np.float32)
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


def print_graph_diagnostics(metrics):
    print("\n" + "=" * 65)
    print("[一次性图诊断] PE 与固定 KNN 在所有种子、所有划分中共用")
    print(f"节点数: {metrics['num_nodes']} | K={metrics['K']} | 孤立节点: {metrics['num_isolated_nodes']}")
    print(f"K-NN Label Homophily (unweighted): {metrics['knn_label_homophily_unweighted']:.4f} "
          f"({metrics['knn_label_homophily_unweighted']*100:.2f}%)")
    print(f"K-NN Label Homophily (weighted):   {metrics['knn_label_homophily_weighted']:.4f} "
          f"({metrics['knn_label_homophily_weighted']*100:.2f}%)")
    print(f"Overlap Ratio (PE-KNN vs 1-hop):  {metrics['overlap_ratio']:.4f} "
          f"({metrics['overlap_ratio']*100:.2f}%)")
    print(f"Node Homophily (孤立节点=0):        {metrics['node_homophily_all_nodes_isolated_zero']:.4f} "
          f"({metrics['node_homophily_all_nodes_isolated_zero']*100:.2f}%)")
    print(f"Node Homophily (排除孤立节点):      {metrics['node_homophily_nonisolated_only']:.4f}")
    print("注：同质性诊断使用全部节点标签，但标签从未参与 PE/KNN 构建或模型选择。")
    print("=" * 65 + "\n")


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


# ==================== 四种官方 PyG 图卷积算子（增量扩展；不改原 GAT 类） ====================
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


def make_model(*, in_dim, hidden_dim, num_classes, pe_dim, layer_num,
               k, offset_num, temperature, dropout):
    """工厂：旧 gat+pebsam(/speed) 返回原始 SpatialGAT，训练路径保持原样。"""
    args = dict(in_dim=in_dim, hidden_dim=hidden_dim, num_classes=num_classes,
                pe_dim=pe_dim, layer_num=layer_num, k=k, offset_num=offset_num,
                temperature=temperature, dropout=dropout)
    if MODEL_VARIANT == "none":
        return StructureOnlyGNN(**args, backbone=GNN_BACKBONE)
    if GNN_BACKBONE == "gat":
        return SpatialGAT(**args)   # 必须保留此分支：旧类、旧初始化顺序、旧 forward
    return SpatialGNNWithBackbone(**args, backbone=GNN_BACKBONE)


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


# ============================================================
# 官方 Filtered 数据集：Seed1 搜索 + 5 种子评估（修订版）
# ============================================================


def run_one_seed(data, config, seed, num_splits,
                 hidden_dim, pe_dim, layer_num, k, offset_num, temperature,
                 epochs, patience, weight_decay, device, verbose=True):
    """依次运行所有官方划分。

    - 每个划分独立设置随机种子，避免前一个划分的 early-stop 改变初始化。
    - 仅验证集用于选择最佳 epoch；测试集仅在恢复最佳权重后评估一次。
    """
    acc_list, val_list, best_epochs = [], [], []
    lr = float(config["lr"])
    dropout = float(config["dropout"])

    for split_idx in range(num_splits):
        set_seed(seed + 1000 * split_idx)
        train_mask = data.train_mask[:, split_idx]
        val_mask = data.val_mask[:, split_idx]
        test_mask = data.test_mask[:, split_idx]

        model = make_model(
            in_dim=data.num_features,
            hidden_dim=hidden_dim,
            num_classes=int(data.y.max().item()) + 1,
            pe_dim=pe_dim,
            layer_num=layer_num,
            k=k,
            offset_num=offset_num,
            temperature=temperature,
            dropout=dropout,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=min(1e-4, lr * 0.1)
        )
        loss_fn = nn.CrossEntropyLoss()

        best_val_acc = -float("inf")
        best_epoch = 0
        best_state = None
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            loss, train_acc = train(model, data, train_mask, optimizer, loss_fn)
            val_acc = evaluate(model, data, val_mask)
            if val_acc > best_val_acc:
                best_val_acc = float(val_acc)
                best_epoch = epoch
                # CPU 克隆权重，避免增加显存占用；绝不根据测试集选取模型。
                best_state = {
                    key: tensor.detach().cpu().clone()
                    for key, tensor in model.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1

            scheduler.step()
            if verbose and (epoch % 20 == 0 or epoch == 1):
                print(f"    Split {split_idx+1:2d} Epoch {epoch:03d} "
                      f"Loss {loss:.4f} Train {train_acc:.4f} "
                      f"Val {val_acc:.4f} BestVal {best_val_acc:.4f}")
            if patience_counter >= patience:
                if verbose:
                    print(f"    Split {split_idx+1}: Early stopping at epoch {epoch}")
                break

        assert best_state is not None
        model.load_state_dict(best_state)
        test_acc = float(evaluate(model, data, test_mask))
        acc_list.append(test_acc)
        val_list.append(best_val_acc)
        best_epochs.append(best_epoch)
        if verbose:
            print(f"    Split {split_idx+1:2d}: best epoch={best_epoch}, "
                  f"bestVal={best_val_acc:.4f}, test={test_acc:.4f}")
        del model, optimizer, scheduler, best_state

    return acc_list, val_list, best_epochs


def save_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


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


def _benchmark_selected_config(result_dir):
    """优先从当前数据集 5-seed 搜索结果读取超参数；否则明确标注回退。"""
    config = {"lr": float(EFFICIENCY_FALLBACK_LR),
              "dropout": float(EFFICIENCY_FALLBACK_DROPOUT)}
    source = "fallback_manual_not_yet_hpo_selected"
    summary_path = result_dir / "final_summary.json"
    if EFFICIENCY_USE_TUNED_HPARAMS and summary_path.is_file():
        info = json.loads(summary_path.read_text(encoding="utf-8"))
        if str(info.get("dataset", "")).lower() != DATASET_NAME.lower():
            raise ValueError(f"超参数结果来自其他数据集：{summary_path}")
        if info.get("pe_type", "katz") != "katz":
            raise ValueError("效率实验只能复用 Katz PE 的 HPO 结果")
        if info.get("model_variant", "pebsam") != MODEL_VARIANT:
            raise ValueError("效率实验的模型版本与历史 HPO 不一致，不能复用超参数")
        expected_pe_dim = 1 if MODEL_VARIANT == "pebsam_speed" else 8
        if info.get("pe_dimension", expected_pe_dim) != expected_pe_dim:
            raise ValueError("效率实验的 PE 维度与历史 HPO 不一致")
        stored_transform = info.get("transform")
        if stored_transform is not None and stored_transform != TRANSFORM_NAME:
            raise ValueError(f"已有 HPO 用的特征预处理 {stored_transform}，当前是 {TRANSFORM_NAME}；不能直接复用其最优参数")
        if stored_transform is None:
            print("[效率] 旧版 HPO 结果未记录 transform；请自行确认它与当前输入特征预处理一致。")
        best = info.get("selected_hyperparameters", {})
        if not {"lr", "dropout"}.issubset(best):
            raise ValueError(f"final_summary.json 缺少 lr/dropout：{summary_path}")
        config = {"lr": float(best["lr"]), "dropout": float(best["dropout"])}
        source = "from_final_summary_json"
    elif EFFICIENCY_USE_TUNED_HPARAMS:
        print("[效率] 未发现已完成的 HPO 配置；暂用手动 LR/Dropout 测速，写论文前请复测最优配置。")
    return config, source


def benchmark_actor_efficiency(data, result_dir, device, model_params, preprocess_times):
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

    config, config_source = _benchmark_selected_config(result_dir)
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
        "knn_search_method": ("rank_window_1d_exact" if MODEL_VARIANT == "pebsam_speed"
                              else "chunked_all_pairs_exact"),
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


def main():
    # 旧模型原样运行；新增 none 和四骨干为互不覆盖的实验分支。
    if MODEL_VARIANT not in ("none", "pebsam", "pebsam_speed"):
        raise ValueError(f"非法 MODEL_VARIANT={MODEL_VARIANT}")
    if GNN_BACKBONE not in ("gat", "gcn", "gin", "graphsage"):
        raise ValueError(f"非法 GNN_BACKBONE={GNN_BACKBONE}")
    hidden_dim = 64
    pe_dim = (0 if MODEL_VARIANT == "none" else
              1 if MODEL_VARIANT == "pebsam_speed" else 8)
    layer_num = 2
    k = 2
    offset_num = 1
    temperature = 0.25
    weight_decay = 5e-4
    #weight_decay = 1e-3
    epochs = 1000
    patience = 100
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    knn_search_method = ("none" if MODEL_VARIANT == "none" else
                         "rank_window_1d_exact" if MODEL_VARIANT == "pebsam_speed"
                         else "chunked_all_pairs_exact")
    if GNN_BACKBONE == "gat" and MODEL_VARIANT != "none":
        # 保持旧实验日志原样，不额外改动旧 GAT+PEBSAM 分支。
        print("Dataset:", DATASET_NAME, "| variant:", MODEL_VARIANT,
              "| PE:", PE_TYPE, "| dim:", pe_dim,
              "| KNN:", knn_search_method, "| device:", device)
    else:
        print("Dataset:", DATASET_NAME, "| backbone:", GNN_BACKBONE,
              "| variant:", MODEL_VARIANT,
              "| PE:", ("not_used" if MODEL_VARIANT == "none" else PE_TYPE),
              "| dim:", pe_dim, "| KNN:", knn_search_method, "| device:", device)
    if PE_TYPE not in ("katz", "laplacian", "ase", "landmark_sp"):
        raise ValueError(f"非法 PE_TYPE={PE_TYPE}")
    data = load_dataset(DATASET_NAME)
    data.edge_index, _ = remove_self_loops(data.edge_index)
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    assert data.is_undirected(), "GAT 与 Katz 需要一致的无向边"
    root_results = Path(__file__).resolve().parent / f"pebsam_hpo_5seeds_{DATASET_NAME}"
    # 绝对不覆盖已跑完的旧 GAT+Katz PEBSAM/Speed 结果。
    if MODEL_VARIANT == "none":
        result_dir = root_results / "backbone_baselines" / GNN_BACKBONE
    elif GNN_BACKBONE != "gat":
        result_dir = root_results / "backbone_comparisons" / GNN_BACKBONE / MODEL_VARIANT / f"pe_{PE_TYPE}"
    elif MODEL_VARIANT == "pebsam":
        result_dir = root_results if PE_TYPE == "katz" else root_results / f"pe_{PE_TYPE}"
    else:
        result_dir = root_results / "pebsam_speed" / f"pe_{PE_TYPE}"
    # 只有旧 GAT 目录加覆盖保护；none 和其他骨干始终写各自独立子目录。
    if (PROTECT_COMPLETED_LEGACY_RESULTS and RUN_TRAINING
            and GNN_BACKBONE == "gat" and MODEL_VARIANT != "none"
            and (result_dir / "final_summary.json").is_file()):
        print(f"[保护已有结果] 检测到完成的旧 GAT 实验：{result_dir / 'final_summary.json'}")
        print("[保护已有结果] 本次不重复训练、不覆盖原有 CSV/JSON。")
        print("如确实需要重跑此配置，请手动设置 PROTECT_COMPLETED_LEGACY_RESULTS=False。")
        return
    result_dir.mkdir(parents=True, exist_ok=True)

    # 全部四种 PE 使用无向图，所有种子和官方划分共用一份缓存张量。
    # 只有 Katz 进入效率/复杂度测量；另外三种绝不调用 Katz 冷启动计时。
    measure_katz_efficiency = (PE_TYPE == "katz" and RUN_EFFICIENCY_BENCHMARK
                               and DATASET_NAME.lower() == EFFICIENCY_ONLY_DATASET
                               and GNN_BACKBONE == "gat" and MODEL_VARIANT != "none")
    if RUN_EFFICIENCY_BENCHMARK and not measure_katz_efficiency and GNN_BACKBONE != "gat":
        print("[效率] 现有计时函数仅支持旧 GAT PEBSAM/Speed，非 GAT 骨干跳过该计时。")
    if RUN_EFFICIENCY_BENCHMARK and PE_TYPE != "katz":
        print(f"[效率] PE_TYPE={PE_TYPE}，跳过效率测试（仅 Katz 基准参与复杂度实验）")
    if MODEL_VARIANT == "none":
        # 空占位张量只用于兼容旧 train/evaluate 的调用签名，不构建任何 PE 或 KNN。
        # 真实模型 StructureOnlyGNN.forward 完全忽略这三个参数。
        data.katz_pe = torch.empty((data.num_nodes, 0), dtype=torch.float32)
        data.knn_idx = torch.empty((data.num_nodes, 0), dtype=torch.long)
        data.knn_weights = torch.empty((data.num_nodes, 0), dtype=torch.float32)
        print("[none] 无 PE、无 KNN、无 FiLM、无空间分支、无门控；仅运行图骨干。")
        prep_times = {"model_variant": "none", "pe_dimension": 0,
                      "knn_search_method": "none", "pe_type": "not_used"}
    else:
        cache_id = _graph_fingerprint(data.edge_index, data.num_nodes, pe_dim, 1.0)
        cache_path = result_dir / f"katz_pe_{cache_id[:20]}.npy"
        katz_cache_existed = bool(PE_TYPE == "katz" and KATZ_DISK_CACHE and cache_path.is_file())
        start_pe = time.perf_counter() if PE_TYPE == "katz" else None
        data.katz_pe, pe_sha256 = load_or_compute_pe(
            data.edge_index, data.num_nodes, pe_dim, result_dir, PE_TYPE)
        # data.katz_pe 是现有模型中的通用 PE 接口名称；非 Katz 时也存当前 PE。
        if PE_TYPE == "katz":
            katz_access_s = time.perf_counter() - start_pe
            if katz_cache_existed:
                katz_fresh_compute_s = None
                if measure_katz_efficiency and EFFICIENCY_MEASURE_COLD_KATZ_WHEN_CACHED:
                    print("[效率] 额外计算一次 Katz 冷启动，仅测时，不修改训练 PE")
                    start_cold = time.perf_counter()
                    timing_pe = compute_katz_pe(data.edge_index, data.num_nodes, pe_dim=pe_dim)
                    katz_fresh_compute_s = time.perf_counter() - start_cold
                    if timing_pe.shape != data.katz_pe.shape:
                        raise RuntimeError("测时 Katz 维度异常")
                    del timing_pe
            else:
                katz_fresh_compute_s = katz_access_s
        else:
            katz_access_s = None
            katz_fresh_compute_s = None
        start_knn = time.perf_counter() if PE_TYPE == "katz" else None
        if MODEL_VARIANT == "pebsam_speed":
            data.knn_idx, data.knn_weights = build_exact_knn_1d_rank_window(
                data.katz_pe, k, temperature=temperature, verify=VERIFY_SPEED_KNN)
        else:
            data.knn_idx, data.knn_weights = build_fixed_knn(
                data.katz_pe, k, KNN_CHUNK_SIZE, temperature)
        knn_build_s = (time.perf_counter() - start_knn) if PE_TYPE == "katz" else None
        prep_times = {
            "model_variant": MODEL_VARIANT,
            "pe_dimension": pe_dim,
            "knn_search_method": knn_search_method,
            "knn_theoretical_complexity": (
                "O(N log N + N K log K), extra memory O(NK)"
                if MODEL_VARIANT == "pebsam_speed"
                else "O(N^2 d) distance calculations, chunked extra memory O(BN+NK)"),
            "pe_type": PE_TYPE,
            "katz_cache_was_present": katz_cache_existed if PE_TYPE == "katz" else None,
            "katz_access_s": round(katz_access_s, 6) if katz_access_s is not None else None,
            "katz_fresh_compute_s": round(katz_fresh_compute_s, 6) if katz_fresh_compute_s is not None else None,
            "knn_build_s": round(knn_build_s, 6) if knn_build_s is not None else None,
            "total_cold_katz_and_knn_s": (round(katz_fresh_compute_s + knn_build_s, 6)
                                            if katz_fresh_compute_s is not None and knn_build_s is not None else None),
            "definition": "Katz-only efficiency profiling; non-Katz encoding costs excluded."
        }
        diagnostics = compute_graph_diagnostics(
            data.edge_index, data.y, data.knn_idx, data.knn_weights)
        diagnostics.update({"dataset": DATASET_NAME, "model_variant": MODEL_VARIANT,
                            "knn_search_method": knn_search_method,
                            "pe_type": PE_TYPE, "transform": TRANSFORM_NAME,
                            "pe_dimension": pe_dim, "temperature": temperature,
                            "pe_sha256": pe_sha256, "graph_mode": "undirected"})
        print_graph_diagnostics(diagnostics)
        (result_dir / "graph_diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8")
        maybe_save_tsne(data.katz_pe, data.y, data.edge_index, result_dir)
    data = data.to(device)
    if measure_katz_efficiency:
        benchmark_actor_efficiency(
            data, result_dir, device,
            model_params={"hidden_dim": hidden_dim, "pe_dim": pe_dim,
                          "layer_num": layer_num, "k": k,
                          "offset_num": offset_num, "temperature": temperature,
                          "weight_decay": weight_decay},
            preprocess_times=prep_times)
    if not RUN_TRAINING:
        if MODEL_VARIANT == "none":
            print("RUN_TRAINING=False；none 仅检查数据，不训练，也不构建 PE/KNN。")
        else:
            print("RUN_TRAINING=False；指标、PE和可选效率实验已保存，不启动5种子训练。")
        return
    num_splits = data.train_mask.shape[1]
    if num_splits != 10:
        raise ValueError(f"预期官方 10 个划分，实际得到 {num_splits}")
    for split in range(num_splits):
        tr, va, te = (m[:, split] for m in
                      (data.train_mask, data.val_mask, data.test_mask))
        if (tr & va).any() or (tr & te).any() or (va & te).any():
            raise ValueError(f"Split {split+1}: train/val/test 掩码有重合")

    base_kwargs = dict(data=data, num_splits=num_splits, hidden_dim=hidden_dim,
                       pe_dim=pe_dim, layer_num=layer_num, k=k,
                       offset_num=offset_num, temperature=temperature,
                       epochs=epochs, patience=patience,
                       weight_decay=weight_decay, device=device)

    search_seed = SEEDS[0]
    best_config, best_val_mean = None, -float("inf")
    cached_seed1 = None
    search_rows = []

    print("\n=== Phase 1: seed 1 超参数搜索（仅根据验证集选参数） ===")
    for lr in LR_SPACE:
        for dropout in DROPOUT_SPACE:
            config = {"lr": lr, "dropout": dropout}
            tests, vals, epochs_best = run_one_seed(
                config=config, seed=search_seed, verbose=False, **base_kwargs
            )
            val_mean = float(np.mean(vals))
            print(f"lr={lr}, dropout={dropout}, mean_val={val_mean:.4f}")
            for split_idx in range(num_splits):
                # 搜索日志也保留每个划分的验证成绩；不凭测试结果选参数。
                search_rows.append(dict(seed=search_seed, split=split_idx+1,
                                        lr=lr, dropout=dropout,
                                        val_acc=vals[split_idx],
                                        best_epoch=epochs_best[split_idx]))
            if val_mean > best_val_mean:
                best_val_mean = val_mean
                best_config = dict(config)
                cached_seed1 = list(tests)

    save_csv(result_dir / "seed1_hpo.csv", search_rows,
             ["seed", "split", "lr", "dropout", "val_acc", "best_epoch"])
    print(f"Selected: {best_config}, mean validation={best_val_mean:.4f}")

    print("\n=== Phase 2: 固定最优参数，评估 5 种子 × 10 官方划分 ===")
    all_results = []
    per_seed = []
    for seed_idx, seed in enumerate(SEEDS):
        if seed_idx == 0:
            acc_list = cached_seed1  # 复用已经运行过的 seed1 最佳配置
            print("Seed1: 直接复用超参数搜索阶段的结果，不重复训练")
        else:
            acc_list, _, _ = run_one_seed(
                config=best_config, seed=seed, verbose=True, **base_kwargs
            )
        for split_idx, score in enumerate(acc_list):
            all_results.append(dict(seed=seed, split=split_idx+1,
                                    test_acc=score, lr=best_config["lr"],
                                    dropout=best_config["dropout"]))
        seed_mean = float(np.mean(acc_list))
        per_seed.append(dict(seed=seed, split_mean_test_acc=seed_mean,
                             split_std_test_acc=float(np.std(acc_list, ddof=1))))
        print(f"Seed {seed} 10-split mean = {seed_mean*100:.2f}%")

    run_means = np.array([row["split_mean_test_acc"] for row in per_seed])
    all_50 = np.array([row["test_acc"] for row in all_results])
    overall_mean = float(np.mean(run_means))
    seed_std = float(np.std(run_means, ddof=1))
    pooled_std = float(np.std(all_50, ddof=1))

    save_csv(result_dir / "all_50_results.csv", all_results,
             ["seed", "split", "test_acc", "lr", "dropout"])
    save_csv(result_dir / "per_seed_summary.csv", per_seed,
             ["seed", "split_mean_test_acc", "split_std_test_acc"])
    summary = dict(dataset=DATASET_NAME,
                   pe_type=PE_TYPE,
                   model_variant=MODEL_VARIANT,
                   knn_search_method=knn_search_method,
                   pe_dimension=pe_dim,
                   transform=TRANSFORM_NAME,
                   official_splits=num_splits,
                   five_seeds=SEEDS,
                   selected_hyperparameters=best_config,
                   seed1_mean_validation_accuracy=best_val_mean,
                   final_accuracy=overall_mean,
                   sample_std_across_5_seed_means=seed_std,
                   sample_std_across_50_split_seed_results=pooled_std,
                   hyperparameter_selection="seed1 mean validation across 10 official splits",
                   graph_mode="undirected for GAT and selected PE")
    if MODEL_VARIANT == "none" or GNN_BACKBONE != "gat":
        # 仅新增分支记录骨干与总参数量，不修改旧 GAT 结果的 JSON 结构。
        with torch.random.fork_rng(devices=[]):
            ref_model = make_model(
                in_dim=data.num_features, hidden_dim=hidden_dim,
                num_classes=int(data.y.max().item()) + 1,
                pe_dim=pe_dim, layer_num=layer_num, k=k,
                offset_num=offset_num, temperature=temperature,
                dropout=float(best_config["dropout"]))
            params_total = sum(p.numel() for p in ref_model.parameters())
            params_trainable = sum(p.numel() for p in ref_model.parameters() if p.requires_grad)
            del ref_model
        summary.update(gnn_backbone=GNN_BACKBONE,
                       pe_type=("not_used" if MODEL_VARIANT == "none" else PE_TYPE),
                       parameter_count_registered_total=int(params_total),
                       parameter_count_registered_trainable=int(params_trainable),
                       parameter_count_thousands=float(params_total / 1000),
                       pe_used=(MODEL_VARIANT != "none"),
                       baseline_note=("Official PyG convolution with shared embed/2-layer "
                                      "64-dim residual/ELU/dropout/classifier scaffold, no PE"
                                      if MODEL_VARIANT == "none" else None))
        print(f"[参数量] backbone={GNN_BACKBONE}, variant={MODEL_VARIANT}, "
              f"registered_total={params_total:,} ({params_total/1000:.3f}K)")
    (result_dir / "final_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n============== 评估完成 ==============")
    if MODEL_VARIANT == "none" or GNN_BACKBONE != "gat":
        print(f"模型={GNN_BACKBONE} + {MODEL_VARIANT}, "
              f"PE={'not_used' if MODEL_VARIANT == 'none' else PE_TYPE}, "
              f"d={pe_dim}, KNN={knn_search_method}")
    else:
        print(f"模型={MODEL_VARIANT}, PE={PE_TYPE}, d={pe_dim}, KNN={knn_search_method}")
    print(f"5种子平均(每种子先平均10划分): {overall_mean*100:.2f} ± {seed_std*100:.2f}%")
    print(f"全部50次结果的样本标准差: {pooled_std*100:.2f}%")
    print("实验结果:", result_dir)


if __name__ == "__main__":
    main()
