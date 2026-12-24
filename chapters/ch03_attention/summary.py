"""GENERATED from chapters/ch03_attention/main.py (cells tagged `summary`): edit main.py, not this file.

Chapter 03 in one file: the causal mask, scaled dot-product attention, and batched
multi-head attention. Later chapters import the same code from `omni/nn/attention.py`.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(n_tokens, device=None):
    """Return a bool grid where True means 'token i may look at token j' (j <= i)."""
    return torch.ones(n_tokens, n_tokens, dtype=torch.bool, device=device).tril()


def attention(q, k, v, mask=None, dropout_p=0.0):
    """Scaled dot-product attention on tensors shaped (..., tokens, d_head)."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.dropout(torch.softmax(scores, dim=-1), p=dropout_p)
    return weights @ v


class MultiHeadAttention(nn.Module):
    """Batched multi-head attention: all heads in one matrix multiply."""

    def __init__(self, d_model, n_heads, dropout=0.0, causal=True, fused=False):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must split evenly into heads"
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)  # queries, keys, values for all heads
        self.out = nn.Linear(d_model, d_model)
        self.dropout, self.causal, self.fused = dropout, causal, fused

    def forward(self, x):
        """Map x of shape (batch, tokens, d_model) to the same shape."""
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        # (B, T, C) -> (B, heads, T, d_head): each head gets its own slice
        q, k, v = (t.view(B, T, self.n_heads, self.d_head).transpose(1, 2) for t in (q, k, v))
        p = self.dropout if self.training else 0.0
        if self.fused:  # PyTorch's optimized kernel, same math
            y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal, dropout_p=p)
        else:
            mask = causal_mask(T, x.device) if self.causal else None
            y = attention(q, k, v, mask, dropout_p=p)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # glue the heads back together
        return self.out(y)
