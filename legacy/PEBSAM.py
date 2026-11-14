import torch
import torch.nn as nn
import torch.nn.functional as F
from GAT_Style_agg import GATAggregator
from Film import FiLM
from torch_geometric.nn import GATConv
from torch_geometric.nn import GCNConv
from torch_geometric.nn import GINConv
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import add_self_loops
from differentiable_topk import differentiable_topk
import numpy as np



# ----------------------------
# 4. 无偏移的空间聚合层（修改：调用时 exclude_self=True）
# ----------------------------
class PEBSAM(nn.Module):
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

        #self.neighbor_gcn = GCNConv(hidden_dim, hidden_dim)

        #self.neighbor_gin = GINConv(
        #     nn.Sequential(
        #         nn.Linear(hidden_dim, hidden_dim),
        #         nn.ReLU(),
        #         nn.Linear(hidden_dim, hidden_dim)
        #     )
        #)

        #self.neighbor_sage = SAGEConv(hidden_dim, hidden_dim)

        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        self.dropout = dropout
        self.last_g_mean = 0.0

    def forward(self, h, pe, edge_index):
        N = h.size(0)

        # 每个 offset 都直接使用原始 PE 作为查询点
        query_coords = pe.unsqueeze(1).expand(-1, self.offset_num, -1)  # (N, offset_num, pe_dim)

        # 修改点：调用时传入 exclude_self=True，排除自身邻居
        indices, topk_weights = differentiable_topk(query_coords, pe, self.k, self.temperature,
                                                   exclude_self=True)
        #indices, topk_weights = topk_1d_sorted(query_coords, pe, self.k, self.temperature, exclude_self=True)

        # 由于排除自身后实际邻居数可能为 actual_k，动态获取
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

        #neighbor_agg = self.neighbor_gcn(h, edge_index)

        ## 邻居分支：使用 GINConv，手动添加自环
        #edge_index_with_self, _ = add_self_loops(edge_index, num_nodes=N)
        #neighbor_agg = self.neighbor_gin(h, edge_index_with_self)

        #neighbor_agg = self.neighbor_sage(h, edge_index)

        neighbor_agg = F.dropout(neighbor_agg, p=self.dropout, training=self.training)

        g = self.gate(torch.cat([neighbor_agg, spatial_agg], dim=-1))
        fused = g * neighbor_agg + (1 - g) * spatial_agg

        #self.last_g_mean = g.mean().item()

        h_new = fused + h
        h_new = F.elu(h_new)
        return h_new

