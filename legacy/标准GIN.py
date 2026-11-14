import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import WikipediaNetwork
from torch_geometric.datasets import WebKB
from load_geom_gcn_splits import load_geom_gcn_splits
from torch_geometric.nn import GINConv
from torch_geometric.utils import add_self_loops
import numpy as np
import random
from torch_geometric.datasets import Actor
from torch_geometric.datasets import Planetoid

# ----------------------------
# 标准 GIN 模型
# ----------------------------
class GINBaseline(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, layer_num=2, dropout=0.5):
        super().__init__()
        self.embed = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList()
        for _ in range(layer_num):
            # GINConv 内部需要一个可学习的 MLP
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            self.layers.append(GINConv(mlp))
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index):
        h = self.embed(x)
        h = F.dropout(h, p=self.dropout, training=self.training)

        # GIN 聚合需要包含自环，因此手动添加
        edge_index_with_self, _ = add_self_loops(edge_index, num_nodes=x.size(0))

        for layer in self.layers:
            h = layer(h, edge_index_with_self)
            h = F.relu(h)                     # GIN 常用 ReLU 激活
            h = F.dropout(h, p=self.dropout, training=self.training)

        h = self.classifier(h)
        return h


# ----------------------------
# 训练与评估函数
# ----------------------------
def train(model, data, train_mask, optimizer, loss_fn):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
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
    out = model(data.x, data.edge_index)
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


def main():
    hidden_dim = 64
    layer_num = 2
    dropout = 0.5
    lr = 0.005
    weight_decay = 5e-4
    epochs = 1000
    patience = 100
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 数据集：Squirrel（无需位置编码，因此不添加 transform）
    #dataset = WikipediaNetwork(
       # root='./data/Squirrel',
       # name='squirrel',
       # geom_gcn_preprocess=True
   # )
    #dataset = WikipediaNetwork(
       # root='./data/Chameleon',
        #name='chameleon',
        #geom_gcn_preprocess=True
    #)
    #dataset = Actor(root='./data/Actor')
    #dataset = Planetoid(root='./data/Cora', name='Cora', split='geom-gcn')
    #dataset = Planetoid(root='./data/Citeseer', name='Citeseer', split='geom-gcn')
    #dataset = Planetoid(root='./data/Pubmed', name='Pubmed', split='geom-gcn')
    #dataset = WebKB(root='./data/Texas', name='Texas')
    #dataset = WebKB(root='./data/Wisconsin', name='Wisconsin')
    dataset = WebKB(root='./data/Cornell', name='Cornell')
    data = dataset[0]

    # 加载Geom-GCN的10折划分
    #load_geom_gcn_splits(data, 'Texas')
    #load_geom_gcn_splits(data, 'Wisconsin', splits_dir='./data/Wisconsin/splits')
    load_geom_gcn_splits(data, 'Cornell', splits_dir='./data/Cornell/splits')


    data = data.to(device)
    num_splits = data.train_mask.size(1)

    num_runs = 10
    seed_base = 12345
    run_means = []

    for run in range(1, num_runs + 1):
        seed = seed_base + run
        set_seed(seed)
        print(f"\n{'='*40}")
        print(f"Run {run}/{num_runs} (seed={seed})")
        print('='*40)

        acc_list = []
        for split_idx in range(num_splits):
            train_mask = data.train_mask[:, split_idx]
            val_mask = data.val_mask[:, split_idx]
            test_mask = data.test_mask[:, split_idx]

            model = GINBaseline(
                in_dim=dataset.num_features,
                hidden_dim=hidden_dim,
                num_classes=dataset.num_classes,
                layer_num=layer_num,
                dropout=dropout
            ).to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs, eta_min=1e-4
            )
            loss_fn = nn.CrossEntropyLoss()

            best_val_acc = 0.0
            best_test_acc = 0.0
            patience_counter = 0

            for epoch in range(1, epochs + 1):
                loss, train_acc = train(model, data, train_mask, optimizer, loss_fn)
                val_acc = evaluate(model, data, val_mask)
                test_acc = evaluate(model, data, test_mask)

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_test_acc = test_acc
                    patience_counter = 0
                else:
                    patience_counter += 1

                scheduler.step()

                if epoch % 20 == 0:
                    print(f"Run {run:2d} Split {split_idx+1:2d} Epoch {epoch:03d} Loss {loss:.4f} "
                          f"Train {train_acc:.4f} Val {val_acc:.4f} Test {test_acc:.4f}")

                if patience_counter >= patience:
                    print(f"Run {run} Split {split_idx+1}: Early stopping at epoch {epoch}")
                    break

            acc_list.append(best_test_acc)
            print(f"Run {run} Split {split_idx+1}: Best Test Acc = {best_test_acc:.4f}")

        run_mean = np.mean(acc_list)
        run_std = np.std(acc_list)
        print(f"Run {run} 10-fold mean: {run_mean:.4f} ± {run_std:.4f}")
        run_means.append(run_mean)

    final_mean = np.mean(run_means)
    final_std = np.std(run_means)
    print("\n" + "="*40)
    print(f"Final result over {num_runs} runs: {final_mean:.4f} ± {final_std:.4f}")
    print("="*40)


if __name__ == "__main__":
    main()