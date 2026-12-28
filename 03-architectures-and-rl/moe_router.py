"""Stage 03: Minimal PyTorch MoE Router + Causal Attention Block."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKMoERouter(nn.Module):
    def __init__(self, dim: int, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.top_k = top_k

    def forward(self, x: torch.Tensor):
        probs = F.softmax(self.gate(x), dim=-1)
        weights, indices = torch.topk(probs, self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights, indices
