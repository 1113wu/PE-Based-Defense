import torch
import torch.nn.functional as F



# ----------------------------
# 1. 基于排序的 1D 最近邻选择函数（支持 softmax 权重）
# ----------------------------
def topk_1d_sorted(query, reference, k, temperature=1.0, exclude_self=True):
    """
    针对 1 维位置编码的高效 Top‑K 选择函数。
    通过排序后直接寻找左右邻居，避免计算 NxN 距离矩阵。
    返回索引和 softmax 权重。

    参数:
        query:     [N, O, 1]  查询点（此处为原始 PE 的重复）
        reference: [N, 1]     所有节点的 PE 值
        k:        每个查询点选择的邻居数
        temperature: softmax 温度参数
        exclude_self: 是否排除自身（通常为 True）

    返回:
        indices: [N, O, k]  最近邻索引
        weights: [N, O, k]  softmax 权重
    """
    N, O, D = query.shape
    assert D == 1, "topk_1d_sorted only supports 1D position encoding"

    # 将 reference 展平并排序
    ref_flat = reference.squeeze(-1)          # (N,)
    sorted_ref, sorted_indices = torch.sort(ref_flat)  # 升序排列
    # 获取每个原始节点在排序列表中的位置（排名）
    inverse_indices = torch.empty_like(sorted_indices)
    inverse_indices[sorted_indices] = torch.arange(N, device=query.device)

    # 查询点也展平为 (N*O,)
    query_flat = query.reshape(-1)            # (N*O,)
    # 由于 query 就是 reference 的重复，查询点对应的原始索引为 0..N-1 重复 O 次
    original_indices = torch.arange(N, device=query.device).unsqueeze(1).expand(N, O).reshape(-1)
    rank = inverse_indices[original_indices]  # (N*O,)

    # 构建候选排名窗口：每个查询点取左右各 k 个邻居（共 2k+1 个，包含自身）
    offsets = torch.arange(-k, k+1, device=query.device)  # (2k+1,)
    cand_ranks = rank.unsqueeze(1) + offsets.unsqueeze(0)  # (N*O, 2k+1)
    # 限制排名在有效范围内
    cand_ranks = torch.clamp(cand_ranks, 0, N-1)

    # 将排名转换为原始节点索引
    cand_indices = sorted_indices[cand_ranks]  # (N*O, 2k+1)

    # 排除自身：将等于查询点原始索引的候选标记为无效（距离设为无穷大）
    query_orig_idx = original_indices  # (N*O,)
    is_self = (cand_indices == query_orig_idx.unsqueeze(1))  # (N*O, 2k+1)
    # 获取候选节点与查询点的距离（平方距离，与 cdist 保持一致）
    cand_pe = ref_flat[cand_indices]          # (N*O, 2k+1)
    query_pe = query_flat.unsqueeze(1)        # (N*O, 1)
    dist = (cand_pe - query_pe) ** 2          # (N*O, 2k+1)
    # 将自身距离设为无穷大
    if exclude_self:
        dist = dist.masked_fill(is_self, float('inf'))

    # 对距离排序，取前 k 个
    topk_dist, topk_pos = torch.topk(dist, k, dim=-1, largest=False)  # (N*O, k)
    # 获取对应的原始节点索引
    topk_indices = torch.gather(cand_indices, 1, topk_pos)  # (N*O, k)

    # 计算 softmax 权重
    weights = F.softmax(-topk_dist / temperature, dim=-1)
    weights = weights.clamp(min=1e-8)
    weights = weights / weights.sum(dim=-1, keepdim=True)

    # 重塑回 (N, O, k)
    indices = topk_indices.view(N, O, k)
    weights = weights.view(N, O, k)

    return indices, weights
