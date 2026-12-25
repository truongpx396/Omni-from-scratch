# GENERATED from chapters/ch06_modern_arch/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch06_modern_arch (see its README for the explanation)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.nn.modern.qknorm import QKNorm
from omni.nn.modern.rope import apply_rope, rope_cache


def causal_offset_mask(new, total, device=None):
    """Bool (new, total): new token i (at position total - new + i) may see positions <= its own."""
    return torch.ones(new, total, dtype=torch.bool, device=device).tril(diagonal=total - new)


class GroupedQueryAttention(nn.Module):
    """Causal attention where groups of query heads share key and value heads."""

    def __init__(self, d_model, n_heads, n_kv_heads=None, rope=True, qk_norm=False, base=1e4):
        super().__init__()
        self.n_heads, self.n_kv = n_heads, n_kv_heads or n_heads
        self.head_dim, self.rope, self.base = d_model // n_heads, rope, base
        self.q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k = nn.Linear(d_model, self.n_kv * self.head_dim, bias=False)
        self.v = nn.Linear(d_model, self.n_kv * self.head_dim, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.qk_norm = QKNorm(self.head_dim) if qk_norm else None

    def forward(self, x, pos=0, cache=None, mask=None, rope=None):
        """x (B, T, C) -> (output, (keys, values) for the cache). `rope`: (cos, sin) to use."""
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        if self.qk_norm is not None:
            q, k = self.qk_norm(q, k)
        if rope is not None:  # angles from the caller, such as time-aligned ones (Chapter 15)
            cos, sin = (t[:, None] if t.dim() == 3 else t for t in rope)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        elif self.rope:
            cos, sin = rope_cache(pos + T, self.head_dim, self.base, x.device)
            q, k = apply_rope(q, cos[pos:], sin[pos:]), apply_rope(k, cos[pos:], sin[pos:])
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        allowed = causal_offset_mask(T, k.shape[2], x.device)
        if mask is not None:
            allowed = allowed & mask
        groups = self.n_heads // self.n_kv
        y = F.scaled_dot_product_attention(q, k.repeat_interleave(groups, 1),
                                           v.repeat_interleave(groups, 1), attn_mask=allowed)
        return self.out(y.transpose(1, 2).reshape(B, T, C)), (k, v)
