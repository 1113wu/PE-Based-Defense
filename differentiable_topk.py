import torch
import torch.nn.functional as F


#排除自身节点，不包括自己
def differentiable_topk(query, reference, k, temperature=1.0, exclude_self=False):
    """
    query: [N, O, D]
    reference: [N, D]
    exclude_self: 若为 True，则取 k+1 个最近邻并丢弃第一个（自身），实际返回 k 个邻居
    """
    N, O, D = query.shape

    # 确定实际取的邻居数 topk_k
    topk_k = k + 1 if exclude_self else k
    if exclude_self and topk_k > N:
        topk_k = N
        actual_k = topk_k - 1  # 去掉自身后剩下的邻居数，可能 < k
    else:
        actual_k = k

    dist = torch.cdist(query, reference.unsqueeze(0)) ** 2   # (N, O, N)

    _, indices = torch.topk(dist, topk_k, dim=-1, largest=False)  # (N, O, topk_k)

    if exclude_self:
        # 丢弃第一个索引（自身），保留 actual_k 个邻居
        indices = indices[:, :, 1:]              # (N, O, actual_k)
        dist_k = dist.gather(2, indices)         # (N, O, actual_k)
        current_k = actual_k
    else:
        dist_k = dist.gather(2, indices)         # (N, O, k)
        current_k = k

    weights = F.softmax(-dist_k / temperature, dim=-1)
    weights = weights.clamp(min=1e-8)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return indices, weights
