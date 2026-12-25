# GENERATED from chapters/ch06_modern_arch/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch06_modern_arch (see its README for the explanation)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.nn.modern.gqa import causal_offset_mask
from omni.nn.modern.rope import apply_rope, rope_cache


def kv_cache_bytes(seq_len, n_layers, d_latent=None, n_kv_heads=None, head_dim=None, nbytes=2):
    """Bytes of cache for seq_len tokens: latents (MLA) or keys and values (MHA, GQA)."""
    per_token = d_latent if d_latent else 2 * n_kv_heads * head_dim
    return seq_len * n_layers * per_token * nbytes


class MultiHeadLatentAttention(nn.Module):
    """Attention whose keys and values are rebuilt from a small cached latent per token."""

    def __init__(self, d_model, n_heads, d_latent, rope=True, base=1e4):
        super().__init__()
        self.n_heads, self.head_dim, self.rope, self.base = n_heads, d_model // n_heads, rope, base
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.down = nn.Linear(d_model, d_latent, bias=False)  # token -> latent (cached)
        self.up_k = nn.Linear(d_latent, d_model, bias=False)  # latent -> keys
        self.up_v = nn.Linear(d_latent, d_model, bias=False)  # latent -> values
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, pos=0, cache=None, mask=None):
        """x (B, T, C) -> (output, all latents so far for the cache)."""
        B, T, C = x.shape
        latents = self.down(x) if cache is None else torch.cat([cache, self.down(x)], dim=1)
        total = latents.shape[1]
        q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.up_k(latents).view(B, total, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.up_v(latents).view(B, total, self.n_heads, self.head_dim).transpose(1, 2)
        if self.rope:
            cos, sin = rope_cache(total, self.head_dim, self.base, x.device)
            q, k = apply_rope(q, cos[pos:], sin[pos:]), apply_rope(k, cos, sin)
        allowed = causal_offset_mask(T, total, x.device)
        if mask is not None:
            allowed = allowed & mask
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        return self.out(y.transpose(1, 2).reshape(B, T, C)), latents
