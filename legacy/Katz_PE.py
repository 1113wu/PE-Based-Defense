import torch
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs
from sklearn.preprocessing import StandardScaler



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
    # except:
    #     lambda_max = max(abs(eigenvalue[0]), 1e-6)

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
