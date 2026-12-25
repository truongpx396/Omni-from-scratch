# GENERATED from chapters/ch06_modern_arch/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch06_modern_arch (see its README for the explanation)."""

import torch
import torch.nn as nn

from omni.nn.modern.swiglu import SwiGLU


def load_balance_loss(probs, experts, n_experts):
    """E * sum_i(share of routed slots that went to expert i * mean router probability of i)."""
    counts = torch.zeros(n_experts, device=probs.device)
    counts.index_add_(0, experts.flatten(), torch.ones(experts.numel(), device=probs.device))
    return n_experts * (counts / experts.numel() * probs.mean(0)).sum()


class MoE(nn.Module):
    """Top-k routed SwiGLU experts. Returns (output, load-balance loss)."""

    def __init__(self, d_model, hidden, n_experts, top_k):
        super().__init__()
        self.n_experts, self.top_k = n_experts, top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(d_model, hidden) for _ in range(n_experts))

    def route(self, x):
        """x (tokens, C) -> (weights, expert ids) of the top k, plus all router logits."""
        logits = self.router(x)
        top = logits.topk(self.top_k, dim=-1)
        return torch.softmax(top.values, dim=-1), top.indices, logits

    def forward(self, x):
        """Send each token to its top-k experts and add up their weighted outputs."""
        flat = x.reshape(-1, x.shape[-1])
        weights, experts, logits = self.route(flat)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token, slot = (experts == e).nonzero(as_tuple=True)
            if token.numel():
                out.index_add_(0, token, expert(flat[token]) * weights[token, slot, None])
        aux = load_balance_loss(torch.softmax(logits, -1), experts, self.n_experts)
        return out.view_as(x), aux
