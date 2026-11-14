import torch
import torch.nn as nn
import torch.nn.functional as F




# ----------------------------
# 2. GAT聚合函数
# ----------------------------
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
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)#
        out = (alpha.unsqueeze(-1) * Wh_neigh).sum(dim=-2)
        return out

