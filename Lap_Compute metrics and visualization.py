import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from torch_geometric.datasets import Actor, WikipediaNetwork
from load_geom_gcn_splits import load_geom_gcn_splits
from torch_geometric.datasets import Planetoid
from torch_geometric.datasets import WebKB
from torch_geometric.transforms import AddLaplacianEigenvectorPE
from torch_geometric.utils import to_undirected


# 计算 k-NN 标签同质性指标（保持不变）
def compute_knn_label_homophily(pe, labels, k, temperature=None, device='cpu'):
    """
    计算每个节点在 PE 空间中的 k 个最近邻（排除自身）中，与自身标签相同的比例。
    """
    pe = pe.to(device)
    labels = labels.to(device)

    dist = torch.cdist(pe, pe, p=2) ** 2
    dist.fill_diagonal_(float('inf'))
    _, indices = torch.topk(dist, k, dim=-1, largest=False)

    neigh_labels = labels[indices]
    same_mask = (neigh_labels == labels.unsqueeze(1)).float()
    ratio_per_node = same_mask.mean(dim=1)
    avg_ratio = ratio_per_node.mean().item()

    if temperature is None:
        return avg_ratio, ratio_per_node
    else:
        dist_k = dist.gather(1, indices)
        weights = torch.softmax(-dist_k / temperature, dim=-1)

        weighted_ratio_per_node = (same_mask * weights).sum(dim=1) / weights.sum(dim=1)
        weighted_avg_ratio = weighted_ratio_per_node.mean().item()
        return avg_ratio, ratio_per_node, weighted_avg_ratio


def compute_knn_graph_overlap(edge_index, pe, node_idx, k, undirected=True):
    """
    计算指定节点在 PE 空间中的 k 个最近邻与其在图中的一阶邻居的重叠情况。

    Args:
        edge_index: PyG 格式的边索引，shape [2, E]
        pe: [N, pe_dim] 位置编码
        node_idx: 目标节点索引
        k: 在 PE 空间中选取的邻居数
        undirected: True=无向图；False=有向图，只取【出邻域】作为图邻居
    Returns:
        knn_indices: PE 空间中 node_idx 的 k 个最近邻索引（排除自身）
        graph_neighbors: 图中 node_idx 的一阶邻居索引
        overlap_indices: 两者的交集
        overlap_ratio: 交集大小 / k
        jaccard: Jaccard 相似度
    """
    device = pe.device
    N = pe.size(0)

    # 1. 计算 PE 空间中的 k 个最近邻（排除自身）
    dist = torch.cdist(pe, pe, p=2) ** 2
    dist.fill_diagonal_(float('inf'))
    _, knn_indices = torch.topk(dist[node_idx], k, largest=False)  # [k]

    # 2. 获取图中的一阶邻居（区分有向/无向）
    if undirected:
        # 无向：所有相连节点
        edge_index_und = to_undirected(edge_index, num_nodes=N)
        mask_src = edge_index_und[0] == node_idx
        mask_dst = edge_index_und[1] == node_idx
        graph_neighbors = torch.cat([edge_index_und[1, mask_src], edge_index_und[0, mask_dst]]).unique()
    else:
        # 有向图修复：只取出边 v -> u，入边不算v的邻居
        mask_src = edge_index[0] == node_idx
        graph_neighbors = edge_index[1, mask_src].unique()

    # 3. 计算交集
    knn_set = set(knn_indices.cpu().numpy().tolist())
    graph_set = set(graph_neighbors.cpu().numpy().tolist())
    overlap = knn_set.intersection(graph_set)

    # 4. 计算指标
    overlap_ratio = len(overlap) / k if k > 0 else 0.0
    union = knn_set.union(graph_set)
    jaccard = len(overlap) / len(union) if len(union) > 0 else 0.0

    return knn_indices.cpu(), graph_neighbors.cpu(), torch.tensor(list(overlap)).long(), overlap_ratio, jaccard


def compute_avg_overlap(edge_index, pe, k, undirected=True):
    N = pe.size(0)
    total_overlap = 0.0
    for v in range(N):
        _, _, _, ratio, _ = compute_knn_graph_overlap(edge_index, pe, v, k, undirected)
        total_overlap += ratio
    return total_overlap / N


def main():
    # 加载数据集（直接应用拉普拉斯位置编码变换）
    pe_dim = 8
    # ========== 重要：请根据 data.is_undirected() 统一控制这个参数 ==========
    # 当 geom_gcn_preprocess=True 时 Squirrel/Chameleon 自动转为无向图，is_undirected=True
    laplacian_is_undirected = True
    transform = AddLaplacianEigenvectorPE(k=pe_dim, attr_name='laplacian_pe', is_undirected=laplacian_is_undirected)

    dataset = Actor(root='./data/Actor', transform=transform)
    #dataset = WikipediaNetwork(root='./data/Squirrel', name='squirrel',
                              # geom_gcn_preprocess=True, transform=transform)
    #dataset = WikipediaNetwork(root='./data/Chameleon', name='chameleon',
                              #geom_gcn_preprocess=True, transform=transform)
    #dataset = Planetoid(root='./data/Cora', name='Cora', split='geom-gcn', transform=transform)
    #dataset = Planetoid(root='./data/Citeseer', name='Citeseer', split='geom-gcn', transform=transform)
    #dataset = WebKB(root='./data/Texas', name='Texas',transform=transform)
    #dataset = WebKB(root='./data/Wisconsin', name='Wisconsin',transform=transform)
    # dataset = WebKB(root='./data/Cornell', name='Cornell',transform=transform)
    # dataset = Planetoid(root='./data/Pubmed', name='Pubmed', split='geom-gcn', transform=transform)
    data = dataset[0]


    # 加载Geom-GCN的10折划分
    # load_geom_gcn_splits(data, 'Texas')  # 需要实现该函数，或手动设置掩码
    # load_geom_gcn_splits(data, 'Wisconsin', splits_dir='./data/Wisconsin/splits')
    # load_geom_gcn_splits(data, 'Cornell', splits_dir='./data/Cornell/splits')


    print("拉普拉斯位置编码已通过 PyG 变换自动计算。")
    print("图是否为无向图：", data.is_undirected())



    # 将 PE 统一放入 data.katz_pe 属性，保持后续代码不变
    data.katz_pe = data.laplacian_pe

    # 评估 k-NN 标签同质性
    pe = data.katz_pe.cpu()
    labels = data.y.cpu()
    k = 2  # 可根据需要调整

    # ========== 和 Laplacian 参数保持一致！ ==========
    avg_overlap = compute_avg_overlap(data.edge_index, pe, k=2, undirected=laplacian_is_undirected)
    print(f"全图平均重叠比例 (k={k}): {avg_overlap:.4f}")


    # ----------------------------
    # To check node overlap on this dataset, uncomment the code below.
    # node_idx sets the index of the selected node.
    # ----------------------------

    # node_idx = 2
    # knn_idx, graph_nbrs, overlap_idx, overlap_ratio, jaccard = compute_knn_graph_overlap(
    #     data.edge_index, pe, node_idx, k, undirected=laplacian_is_undirected
    # )
    # print(f"节点 {node_idx}:")
    # print(f"  PE 空间 {k}-NN 邻居: {knn_idx.tolist()}")
    # print(f"  图一阶邻居: {graph_nbrs.tolist()}")
    # print(f"  重叠邻居: {overlap_idx.tolist()}")
    # print(f"  重叠比例 (overlap/k): {overlap_ratio:.4f}")
    # print(f"  Jaccard 相似度: {jaccard:.4f}")




    avg_hom, per_node, weighted_avg = compute_knn_label_homophily(
        pe, labels, k, temperature=0.5, device='cpu'
    )
    print(f"Weighted homophily: {weighted_avg:.4f}")


    # ----------------------------
    # 2D visualization of Katz positional encoding for each dataset. Uncomment as required.
    # ----------------------------


    # pe_np = data.katz_pe.cpu().numpy()
    # y_np = data.y.cpu().numpy()
    # print("正在计算 t-SNE（可能需要一点时间）...")
    # tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    # pe_2d = tsne.fit_transform(pe_np)
    # plt.figure(figsize=(10, 8))
    # scatter = plt.scatter(pe_2d[:, 0], pe_2d[:, 1], c=y_np, cmap='tab10', s=10, alpha=0.7)
    # plt.colorbar(scatter, label='Class')
    # plt.title('t-SNE projection of Laplacian PE (Squirrel)')
    # plt.xlabel('t-SNE dimension 1')
    # plt.ylabel('t-SNE dimension 2')
    # plt.savefig('lap_pe_squir.pdf', bbox_inches='tight')
    # plt.show()


if __name__ == "__main__":
    main()