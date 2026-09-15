import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.preprocessing import StandardScaler
from load_geom_gcn_splits import load_geom_gcn_splits
from torch_geometric.datasets import WebKB
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from torch_geometric.datasets import Actor
from torch_geometric.datasets import WikipediaNetwork
from torch_geometric.utils import to_undirected, degree
from scipy.sparse.linalg import eigs
def compute_knn_label_homophily(pe, labels, k, temperature=None, device='cpu'):
    """
    计算每个节点在 PE 空间中的 k 个最近邻（排除自身）中，与自身标签相同的比例。

    Args:
        pe: [N, pe_dim] 位置编码张量
        labels: [N] 节点标签张量（整数类型）
        k: 每个节点选择的邻居数
        temperature: 若提供，则额外返回基于距离 softmax 权重的加权同质性比例
        device: 计算设备（'cpu' 或 'cuda'）

    Returns:
        avg_ratio: 所有节点的平均同质性比例（简单平均）
        ratio_per_node: [N] 每个节点的同质性比例
        weighted_avg_ratio: (可选) 使用距离 softmax 加权的平均同质性比例
    """
    pe = pe.to(device)
    labels = labels.to(device)

    N = pe.size(0)
    # 计算平方欧氏距离矩阵 (N, N)
    dist = torch.cdist(pe, pe, p=2) ** 2

    # 排除自身：将对角线设为无穷大
    dist.fill_diagonal_(float('inf'))

    # 取距离最小的 k 个邻居
    _, indices = torch.topk(dist, k, dim=-1, largest=False)  # (N, k)

    # 获取邻居的标签
    neigh_labels = labels[indices]  # (N, k)

    # 计算相同标签的掩码
    same_mask = (neigh_labels == labels.unsqueeze(1)).float()  # (N, k)

    # 每个节点的同质性比例（简单平均）
    ratio_per_node = same_mask.mean(dim=1)  # (N,)
    avg_ratio = ratio_per_node.mean().item()

    if temperature is None:
        return avg_ratio, ratio_per_node
    else:
        # 计算距离的 softmax 权重
        dist_k = dist.gather(1, indices)  # (N, k)
        weights = torch.softmax(-dist_k / temperature, dim=-1)
        weighted_ratio_per_node = (same_mask * weights).sum(dim=1) / weights.sum(dim=1)
        weighted_avg_ratio = weighted_ratio_per_node.mean().item()
        return avg_ratio, ratio_per_node, weighted_avg_ratio

# ----------------------------
# Katz位置编码计算函数
# ----------------------------
def compute_katz_pe(edge_index, num_nodes, pe_dim=8, beta=1.0):
    """
    标准多尺度 Katz 中心性位置编码（无向图）
    """
    #edge_index = to_undirected(edge_index, num_nodes=num_nodes)  # 确保无向
    #edge_index = to_undirected(edge_index)  # 确保无向

    row, col = edge_index.cpu().numpy()
    data = np.ones_like(row)
    adj = sp.csr_matrix((data, (row, col)), shape=(num_nodes, num_nodes))
    adj = adj.astype(np.float64)
    # 判断邻接矩阵是否对称
    is_symmetric = (adj != adj.T).nnz == 0
    print(f"邻接矩阵是否对称: {is_symmetric}")

    # try:
    #     eigenvalue, _ = eigs(adj, k=1, which='LM', return_eigenvectors=False)
    #     lambda_max = max(abs(eigenvalue[0]), 1e-6)
    # except:
    #     lambda_max = 1.0
    try:
        eigenvalues = eigs(adj, k=1, which='LM', return_eigenvectors=False)
        lambda_max = max(abs(eigenvalues[0]), 1e-6)
        print(f"lambda_max = {lambda_max:.6f}")
    except Exception as e:
        print(f"eigs failed: {e}")
        # 使用度数上界作为回退
        rho_upper = max(adj.sum(axis=0).max(), adj.sum(axis=1).max())
        lambda_max = rho_upper if rho_upper > 0 else 1.0
        print(f"Fallback lambda_max = {lambda_max}")

    #lambda_max=1
    alpha_max = 0.9 / lambda_max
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


def main():
    # 加载数据集
    # dataset = WikipediaNetwork(root='./data/Chameleon', name='chameleon', geom_gcn_preprocess=True)
    # dataset = WikipediaNetwork(root='./data/Squirrel', name='squirrel', geom_gcn_preprocess=True)
    # dataset = Actor(root='./data/Actor')
    # dataset = Planetoid(root='./data/Cora', name='Cora', split='geom-gcn')
    # dataset = Planetoid(root='./data/Citeseer', name='Citeseer', split='geom-gcn')
    # dataset = Planetoid(root='./data/Pubmed', name='Pubmed', split='geom-gcn')
    # dataset = WebKB(root='./data/Wisconsin', name='Wisconsin', transform=transform)
    # dataset = WebKB(root='./data/Cornell', name='Cornell', transform=transform)
    dataset = WebKB(root='./data/Texas', name='Texas')
    data = dataset[0]



    # 加载Geom-GCN的10折划分
    #load_geom_gcn_splits(data, 'Texas')  # 需要实现该函数，或手动设置掩码
    #load_geom_gcn_splits(data, 'Wisconsin', splits_dir='./data/Wisconsin/splits')
    #load_geom_gcn_splits(data, 'Cornell', splits_dir='./data/Cornell/splits')



    print("计算Katz位置编码...")
    katz_pe = compute_katz_pe(data.edge_index, data.num_nodes, pe_dim=8)
    data.katz_pe = katz_pe
    print("Katz位置编码计算完成。")




    pe = data.katz_pe.cpu()  # 确保在 CPU 上
    labels = data.y.cpu()
    k = 2  # 与模型中的 k 一致




    avg_hom, per_node, weighted_avg = compute_knn_label_homophily(
        pe, labels, k, temperature=0.5, device='cpu'
    )
    print(f"Weighted homophily: {weighted_avg:.4f}")


    # ----------------------------
    # 2D visualization of Katz positional encoding for each dataset. Uncomment as required.
    # ----------------------------


    # # 检查孤立节点数量，如果存在则给 PE 加微小噪声（避免所有孤立节点完全重叠）
    # edge_index_und = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    # deg = degree(edge_index_und[0], num_nodes=data.num_nodes)
    # isolated_mask = (deg == 0)
    # num_isolated = isolated_mask.sum().item()
    # print(f"孤立节点数量: {num_isolated}")
    #
    # if num_isolated > 0:
    #     # 给孤立节点的 PE 添加非常小的噪声，以在 t-SNE 中分散它们
    #     noise = torch.randn_like(data.katz_pe[isolated_mask]) * 1e-3
    #     data.katz_pe[isolated_mask] += noise
    #     print("已给孤立节点 PE 添加微小噪声以避免完全重叠。")
    #
    # pe_np = data.katz_pe.cpu().numpy()
    # y_np = data.y.cpu().numpy()
    #
    # # 使用 t-SNE 降维到 2D
    # print("正在计算 t-SNE（可能需要一点时间）...")
    # tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    # pe_2d = tsne.fit_transform(pe_np)
    #
    # # 绘制散点图
    # plt.figure(figsize=(10, 8))
    # scatter = plt.scatter(pe_2d[:, 0], pe_2d[:, 1], c=y_np, cmap='tab10', s=10, alpha=0.7)
    # plt.colorbar(scatter, label='Class')
    # plt.title('t-SNE projection of Katz PE (Squirrel)')
    # plt.xlabel('t-SNE dimension 1')
    # plt.ylabel('t-SNE dimension 2')
    # plt.savefig('katz_pe_squir.pdf', bbox_inches='tight')
    # plt.show()


if __name__ == "__main__":
    main()