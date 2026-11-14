import torch.nn as nn





# ----------------------------
# 3. FiLM调制层
# ----------------------------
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
