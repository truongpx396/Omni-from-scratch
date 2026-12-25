# GENERATED from chapters/ch06_modern_arch/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch06_modern_arch (see its README for the explanation)."""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from omni.nn.gpt import MLP
from omni.nn.modern.gqa import GroupedQueryAttention
from omni.nn.modern.kvcache import KVCache
from omni.nn.modern.mla import MultiHeadLatentAttention
from omni.nn.modern.moe import MoE
from omni.nn.modern.rmsnorm import RMSNorm
from omni.nn.modern.swiglu import SwiGLU


@dataclass
class ModernConfig:
    """Shape and switches of a modern decoder. Defaults: RoPE, RMSNorm, SwiGLU, attention heads."""

    vocab_size: int = 32768
    seq_len: int = 1024
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int | None = None  # fewer than n_heads: grouped-query attention
    ffn_hidden: int | None = None  # default: 8/3 d for SwiGLU, 4 d for GELU
    pos: str = "rope"  # rope | learned
    norm: str = "rmsnorm"  # rmsnorm | layernorm
    ffn: str = "swiglu"  # swiglu | gelu
    qk_norm: bool = False
    attention: str = "gqa"  # gqa | mla
    d_latent: int = 64  # MLA latent size
    n_experts: int = 1  # more than 1: mixture-of-experts
    top_k: int = 1
    aux_weight: float = 0.01  # weight of the load-balance loss
    norm_eps: float = 1e-6
    rope_base: float = 10000.0
    dropout: float = 0.0


def from_config(cls, cfg):
    """Build a ModernConfig from an omni stage config (model.* and data.seq_len)."""
    m = cfg.model
    moe = m.moe if m.moe.get("enabled") else {"n_experts": 1, "top_k": 1}
    return cls(vocab_size=m.vocab_size, seq_len=cfg.data.seq_len, d_model=m.d_model,
               n_layers=m.n_layers, n_heads=m.n_heads, n_kv_heads=m.n_kv_heads,
               pos="learned" if m.pos == "learned" else "rope",
               norm="layernorm" if m.norm == "layernorm" else "rmsnorm",
               ffn="gelu" if m.ffn == "gelu" else "swiglu", qk_norm=m.qk_norm,
               n_experts=moe["n_experts"], top_k=moe["top_k"], dropout=m.dropout)


def hidden_size(c):
    """Feed-forward width: c.ffn_hidden, or 8/3 d rounded to 64 (SwiGLU), or 4 d (GELU)."""
    if c.ffn_hidden:
        return c.ffn_hidden
    return 4 * c.d_model if c.ffn == "gelu" else int(round(8 * c.d_model / 3 / 64) * 64) or 64


ModernConfig.from_config = classmethod(from_config)


class ModernBlock(nn.Module):
    """Pre-norm block with switchable norm, attention and feed-forward parts."""

    def __init__(self, c):
        super().__init__()
        norm = (lambda: RMSNorm(c.d_model, c.norm_eps)) if c.norm == "rmsnorm" else (
            lambda: nn.LayerNorm(c.d_model))
        self.norm1, self.norm2 = norm(), norm()
        rope = c.pos == "rope"
        if c.attention == "mla":
            self.attn = MultiHeadLatentAttention(c.d_model, c.n_heads, c.d_latent, rope,
                                                 c.rope_base)
        else:
            self.attn = GroupedQueryAttention(c.d_model, c.n_heads, c.n_kv_heads, rope, c.qk_norm,
                                              c.rope_base)
        if c.n_experts > 1:
            self.ffn = MoE(c.d_model, hidden_size(c), c.n_experts, c.top_k)
        else:
            self.ffn = SwiGLU(c.d_model, hidden_size(c)) if c.ffn == "swiglu" else MLP(c)

    def forward(self, x, pos=0, cache=None, mask=None, rope=None):
        """Return (x, new cache entry, load-balance loss)."""
        extra = {} if rope is None else {"rope": rope}  # only grouped-query attention takes angles
        a, new_cache = self.attn(self.norm1(x), pos, cache, mask, **extra)
        x = x + a
        f = self.ffn(self.norm2(x))
        f, aux = f if isinstance(f, tuple) else (f, x.new_zeros(()))
        return x + f, new_cache, aux


class ModernGPT(nn.Module):
    """A decoder-only language model built from ModernBlocks."""

    def __init__(self, c):
        super().__init__()
        self.config, self.gradient_checkpointing = c, False
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.pos_emb = nn.Embedding(c.seq_len, c.d_model) if c.pos == "learned" else None
        self.blocks = nn.ModuleList(ModernBlock(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.d_model, c.norm_eps) if c.norm == "rmsnorm" else nn.LayerNorm(
            c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        for name, p in self.named_parameters():
            if p.dim() >= 2 and "tok_emb" not in name:
                scale = 1 / math.sqrt(2 * c.n_layers) if name.endswith(("out.weight", "down.weight",
                                                                        "proj.weight")) else 1
                nn.init.normal_(p, 0.0, 0.02 * scale)
        nn.init.normal_(self.tok_emb.weight, 0.0, 0.02)

    def new_cache(self):
        """An empty KV cache with one slot per block."""
        return KVCache(self.config.n_layers)


def forward(self, idx, targets=None, cache=None, doc_ids=None, embeds=None, rope=None):
    """idx (B, T) -> (logits, loss). Loss includes the load-balance term for experts."""
    pos = cache.length if cache is not None else 0
    x = self.tok_emb(idx) if embeds is None else embeds
    if self.pos_emb is not None:
        x = x + self.pos_emb(torch.arange(pos, pos + idx.shape[1], device=idx.device))
    mask = None
    if doc_ids is not None:
        mask = (doc_ids[:, :, None] == doc_ids[:, None, :])[:, None]  # (B, 1, T, T)
    aux_total = x.new_zeros(())
    for i, block in enumerate(self.blocks):
        past = cache.layers[i] if cache is not None else None
        if self.gradient_checkpointing and self.training and cache is None:
            x, new, aux = checkpoint(block, x, pos, None, mask, rope, use_reentrant=False)
        else:
            x, new, aux = block(x, pos, past, mask, rope)
        if cache is not None:
            cache.layers[i] = new
        aux_total = aux_total + aux
    logits = self.head(self.norm(x))
    if targets is None:
        return logits, None
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    return logits, loss + self.config.aux_weight * aux_total * (self.config.n_experts > 1)


ModernGPT.forward = forward
