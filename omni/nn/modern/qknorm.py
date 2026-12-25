# GENERATED from chapters/ch06_modern_arch/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch06_modern_arch (see its README for the explanation)."""

import torch.nn as nn

from omni.nn.modern.rmsnorm import RMSNorm


class QKNorm(nn.Module):
    """RMSNorm on every query head and every key head, before the attention scores."""

    def __init__(self, head_dim, eps=1e-6):
        super().__init__()
        self.q_norm, self.k_norm = RMSNorm(head_dim, eps), RMSNorm(head_dim, eps)

    def forward(self, q, k):
        """Normalize q and k of shape (batch, heads, tokens, head_dim)."""
        return self.q_norm(q), self.k_norm(k)
