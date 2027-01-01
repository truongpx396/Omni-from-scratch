# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 06: Modern architecture
#
# **In one sentence:** you will upgrade your model, one measured step at a time, into the design
# that today's open models use.
#
# **Everyday analogy:** think of tuning up an old car. You swap one part, drive the same test
# route, and keep the part only if the car got better.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Chapter 04 model] --> B[Rotary positions]
#     B --> C[RMSNorm]
#     C --> D[SwiGLU]
#     D --> E[Grouped-query attention]
#     E --> F[QK-norm]
#     F --> G[Modern model]
#     G --> H[KV cache for writing]
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef step fill:#dbe9ff,stroke:#1565c0
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A,G model
#     class B,C,D,E,F step
#     class H out
# ```
#
# Chapter 04 built the Generative Pre-trained Transformer (GPT) design from 2019. Since then, a few
# parts changed in nearly every open model, such as Llama, Qwen and DeepSeek. You will add each one
# and measure what it buys. You will also meet two bigger ideas: latent attention and
# mixture-of-experts.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | add rotary positions, RMSNorm, SwiGLU, grouped-query and latent attention, QK-norm, mixture-of-experts and a KV cache; measure each one |
# | **You need** | Chapter 04 (the model) and Chapter 05 (training) |
# | **Reading time** | about 90 minutes |
# | **Compute** | about 3 minutes on a laptop CPU. Full run: about 3 hours on one 24 GB GPU. |
# | **Tracks** | required for every track |

# %% [markdown]
# ## Setup
#
# We reuse the tokenizer, the data loader and the training loop from earlier chapters. One small
# training run per upgrade gives us a fair comparison: same data, same steps, same seed.

# %%
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from omni.core.config import load_config
from omni.data.prepare_text import prepare_shards
from omni.data.text import TokenData
from omni.tokenizers.bpe import BPETokenizer
from omni.train.loop import train

torch.manual_seed(0)
WORK = Path("../../runs/ch06-notebook")
text = Path("../../data/samples/text/fineweb_edu_sample.txt").read_text(encoding="utf-8")
tok = BPETokenizer.train(text, vocab_size=2048)
prepare_shards(text, tok, WORK / "data", val_fraction=0.05)
data = TokenData(WORK / "data")

# %% [markdown]
# Here is the test drive. It trains a model for a few hundred steps, then reports the validation
# loss, the speed, the size, and the memory each new token needs while writing.

# %%
ABLATION = load_config("configs/ablation.toml")
if os.environ.get("OMNI_SMOKE"):  # the chapter's tests set this to keep their run short
    ABLATION.train.max_steps = ABLATION.eval.every_steps = 40


def test_drive(name, model, kv_bytes_per_token):
    """Train `model` briefly with the ablation config; print one row of the results table."""
    torch.manual_seed(0)
    start = time.perf_counter()
    result = train(model, data, ABLATION)
    tokens = ABLATION.train.max_steps * ABLATION.train.batch_size * ABLATION.data.seq_len
    speed = tokens / (time.perf_counter() - start)
    params = sum(p.numel() for p in model.parameters())
    print(f"{name:24s} val loss {result['val_loss']:.3f}   {speed:8,.0f} tok/s   "
          f"{params / 1e6:.2f}M params   {kv_bytes_per_token:5,} B/token cache")
    return result["val_loss"]

# %% [markdown]
# Start with the baseline: Chapter 04's model at the ablation size.

# %%
from omni.nn.gpt import GPT, GPTConfig

base_cfg = GPTConfig(vocab_size=2048, seq_len=128, d_model=128, n_layers=4, n_heads=4)
# Cache per token: keys + values, 4 layers x 128 numbers x 2 bytes each (16-bit numbers).
test_drive("baseline (Chapter 04)", GPT(base_cfg), 2 * 4 * 128 * 2)

# %% [markdown]
# **Expected output** (timings depend on your machine)
#
# ```text
# baseline (Chapter 04)    val loss 5.788     19,819 tok/s   1.07M params   2,048 B/token cache
# ```

# %% [markdown]
# ## 1. Rotary position embeddings (RoPE)
#
# Chapter 04 added a learned vector per position. That has two problems. The model cannot read
# past the last position it learned. And attention cares about how far apart two words are, not
# where they sit in absolute terms.
#
# **Rotary position embeddings** fix both. They rotate each query and key vector by an angle that
# grows with its position. Pair the numbers of a vector into 2-D points, and turn each point.
#
# **By hand:** take a single pair (1, 0) and an angle of 90° per position. At position 1 it becomes
# (0, 1). At position 2 it becomes (−1, 0). The dot product of two rotated vectors depends only on
# the *difference* of their angles, so only relative distance matters.
#
# Each pair spins at its own speed, from fast to very slow. Fast pairs track nearby words. Slow
# pairs track far-away ones. This cell becomes `omni/nn/modern/rope.py`.

# %% tags=["export=omni/nn/modern/rope.py"]
import torch


def rope_cache(seq_len, head_dim, base=10000.0, device=None):
    """Cosine and sine tables of shape (seq_len, head_dim // 2)."""
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    angles = torch.arange(seq_len, device=device).float()[:, None] * theta[None, :]
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs (x[i], x[i + d/2]) of x (..., tokens, head_dim) by their position's angle."""
    x1, x2 = x.float().chunk(2, dim=-1)
    rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated.type_as(x)

# %% [markdown]
# Check the hand example: one pair, rotated by 90° per position. A `head_dim` of 2 with base
# `1e-9` gives an angle of about 1 radian per step, so we build the 90° tables directly instead.

# %%
import math

from omni.nn.modern.rope import apply_rope, rope_cache

angles = torch.tensor([[0.0], [math.pi / 2], [math.pi]])  # positions 0, 1, 2
point = torch.tensor([[1.0, 0.0]]).repeat(3, 1)
print(apply_rope(point, angles.cos(), angles.sin()).round(decimals=4) + 0.0)  # + 0.0 drops -0

# %% [markdown]
# **Expected output**
#
# ```text
# tensor([[ 1.,  0.],
#         [ 0.,  1.],
#         [-1.,  0.]])
# ```

# %% [markdown]
# ## 2. RMSNorm
#
# Layer normalization subtracts the mean and divides by the spread. **RMSNorm** skips the mean and
# divides by the root mean square (RMS) only. It has no bias. It works as well, and it is cheaper.
#
# **By hand:** for [3, 4], the root mean square is √((9 + 16) / 2) = 3.5355. So the result is
# [0.8485, 1.1314].

# %% tags=["export=omni/nn/modern/rmsnorm.py"]
import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Divide by the root mean square, then scale by a learned weight (no mean, no bias)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        """Normalize the last dimension of x."""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

# %% [markdown]
# Check the hand example.

# %%
from omni.nn.modern.rmsnorm import RMSNorm

print(RMSNorm(2)(torch.tensor([[3.0, 4.0]])).detach())

# %% [markdown]
# **Expected output**
#
# ```text
# tensor([[0.8485, 1.1314]])
# ```

# %% [markdown]
# ## 3. SwiGLU
#
# The feed-forward block from Chapter 04 widens, applies the Gaussian error linear unit (GELU),
# and narrows. **SwiGLU** adds a
# **gate**: a second widening whose output, passed through a smooth curve called SiLU, multiplies
# the first one. Each hidden unit learns when to open.
#
# To keep the size the same as a 4× GELU block, SwiGLU uses a hidden width of about 8/3 × d,
# because it has three weight matrices instead of two.

# %% tags=["export=omni/nn/modern/swiglu.py"]
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """Gated feed-forward block: down(silu(gate(x)) * up(x))."""

    def __init__(self, d_model, hidden):
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        """Gate the widened vector, then narrow it back."""
        return self.down(F.silu(self.gate(x)) * self.up(x))

# %% [markdown]
# ## 4. Grouped-query attention (GQA)
#
# While writing, a model stores the keys and values of every earlier token: the **key-value (KV)
# cache**. For long texts it can use more memory than the model itself.
#
# **Grouped-query attention** lets several query heads share one key head and one value head.
# With 8 query heads and 2 key-value heads, the cache is four times smaller. Quality barely drops.
# With as many key-value heads as query heads, it is plain multi-head attention (MHA).
#
# Two more options live here. **Query-key normalization (QK-norm)** applies RMSNorm to each query
# and key head, which keeps attention scores from growing out of control in big models. And an optional **mask** lets
# Chapter 07 pack several documents into one sequence.

# %% tags=["export=omni/nn/modern/qknorm.py"]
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

# %% [markdown]
# The attention layer. Keys and values from earlier tokens arrive in `cache`, and the layer returns
# the updated cache. `pos` is the position of the first new token, which rotary embeddings need.

# %% tags=["export=omni/nn/modern/gqa.py"]
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.nn.modern.qknorm import QKNorm
from omni.nn.modern.rope import apply_rope, rope_cache


def causal_offset_mask(new, total, device=None):
    """Bool (new, total): new token i (at position total - new + i) may see positions <= its own."""
    return torch.ones(new, total, dtype=torch.bool, device=device).tril(diagonal=total - new)

# %% [markdown]
# With a cache, the new tokens sit at the end, so the causal mask is shifted: that is the helper
# above. Now the layer itself.

# %% tags=["export=omni/nn/modern/gqa.py"]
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

# %% [markdown]
# ## 5. Multi-head latent attention (MLA)
#
# DeepSeek's models go further. **Multi-head latent attention** squeezes each token into one small
# **latent** vector, and caches only that. When attention needs keys and values, it rebuilds them
# from the latents with two learned layers.
#
# **By hand:** a model with 4 layers, 8 key-value heads of size 8 caches 2 × 8 × 8 = 128 numbers per
# token per layer. A latent of size 16 caches 16. That is eight times less memory. Our version
# rebuilds keys on every step to stay simple. Bonus 02 shows the trick that avoids it.

# %% tags=["export=omni/nn/modern/mla.py"]
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.nn.modern.gqa import causal_offset_mask
from omni.nn.modern.rope import apply_rope, rope_cache


def kv_cache_bytes(seq_len, n_layers, d_latent=None, n_kv_heads=None, head_dim=None, nbytes=2):
    """Bytes of cache for seq_len tokens: latents (MLA) or keys and values (MHA, GQA)."""
    per_token = d_latent if d_latent else 2 * n_kv_heads * head_dim
    return seq_len * n_layers * per_token * nbytes

# %% [markdown]
# That helper turns the hand calculation into code. Now the layer: one small layer down to the
# latent, which is cached, and two layers up to keys and values.

# %% tags=["export=omni/nn/modern/mla.py"]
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

# %% [markdown]
# ## 6. Mixture-of-experts (MoE)
#
# A **mixture-of-experts** layer holds several feed-forward blocks, called **experts**. A small
# **router** scores the experts for each token, and only the top k run. The model gets the knowledge
# of many experts while each token pays for only k of them.
#
# One problem: the router may send everything to one favorite expert. A **load-balance loss**
# gently pushes it to spread tokens out. With E experts, it is E × Σᵢ fᵢ · Pᵢ. Here fᵢ is the share
# of tokens sent to expert i, and Pᵢ is the router's average probability for it. Perfect balance
# gives exactly 1.

# %% tags=["export=omni/nn/modern/moe.py"]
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

# %% [markdown]
# ## 7. The modern model
#
# Now assemble everything into one model with switches. Every switch defaults to the modern choice:
# rotary positions, RMSNorm, SwiGLU and grouped-query attention. Turning them back gives Chapter 04's
# design, which is how we run a fair comparison.
#
# Two extras prepare for later chapters. `doc_ids` turns on a document mask for packed sequences
# (Chapter 07). `gradient_checkpointing` trades compute for memory (Chapter 08).

# %% tags=["export=omni/nn/modern/model.py"]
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

# %% [markdown]
# A helper reads these settings from a stage config. Another works out the feed-forward width.

# %% tags=["export=omni/nn/modern/model.py"]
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

# %% [markdown]
# One block: norm, attention, norm, feed-forward. Each part adds back to the input. A block also
# passes its part of the cache along, and its load-balance loss when it holds experts.

# %% tags=["export=omni/nn/modern/model.py"]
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

# %% [markdown]
# The model. Without rotary positions it falls back to learned position vectors, like Chapter 04.
# The output layer is tied to the token embeddings, as before.

# %% tags=["export=omni/nn/modern/model.py"]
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

# %% [markdown]
# The forward pass. With a cache, it reads only the new tokens and appends to the cache. With
# `doc_ids`, a token may only look at earlier tokens of the same document. Two more inputs let later
# chapters reuse this model unchanged: `embeds` replaces the token lookup, so images and sounds can
# enter as vectors (Chapter 13), and `rope` supplies the rotation angles (Chapter 15).

# %% tags=["export=omni/nn/modern/model.py"]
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

# %% [markdown]
# ## 8. The KV cache
#
# Chapter 04's generation recomputed the whole text for every new token. With a cache, the model
# reads each token once. The cache keeps the keys and values (or latents) of everything so far.
# This cell becomes `omni/nn/modern/kvcache.py`.

# %% tags=["export=omni/nn/modern/kvcache.py"]
import torch

from omni.nn.sampling import sample_next


class KVCache:
    """Per-block keys and values (or latents) of every token seen so far."""

    def __init__(self, n_layers):
        self.layers = [None] * n_layers

    @property
    def length(self):
        """Number of tokens already in the cache."""
        first = self.layers[0]
        if first is None:
            return 0
        return first[0].shape[2] if isinstance(first, tuple) else first.shape[1]


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
    """Like Chapter 04's generate, but reading each token only once thanks to the cache."""
    cache = model.new_cache()
    logits, _ = model(idx, cache=cache)
    for _ in range(max_new_tokens):
        nxt = sample_next(logits[:, -1, :], temperature, top_k, top_p)
        idx = torch.cat([idx, nxt], dim=1)
        logits, _ = model(nxt, cache=cache)
    return idx

# %% [markdown]
# Does the cache change the answer? Compare the scores from one full pass with those from
# token-by-token writing. Then measure the speed for 200 new tokens.

# %%
from omni.nn.gpt import GPT as OldGPT
from omni.nn.modern.kvcache import generate as cached_generate
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.nn.sampling import generate as uncached_generate

model = ModernGPT(ModernConfig(vocab_size=2048, seq_len=512, d_model=128, n_layers=4,
                               n_heads=4)).eval()
ids = torch.randint(0, 2048, (1, 30))
with torch.no_grad():
    full, _ = model(ids)
    cache = model.new_cache()
    steps = [model(ids[:, t:t + 1], cache=cache)[0][:, -1] for t in range(30)]
print("cache matches full forward:", torch.allclose(torch.stack(steps, 1), full, atol=1e-4))
old = OldGPT(GPTConfig(vocab_size=2048, seq_len=512, d_model=128, n_layers=4, n_heads=4)).eval()
start = time.perf_counter()
uncached_generate(old, ids, 200, temperature=0)
t_old = time.perf_counter() - start
start = time.perf_counter()
cached_generate(model, ids, 200, temperature=0)
t_new = time.perf_counter() - start
print(f"200 tokens: no cache {t_old:.2f} s   with cache {t_new:.2f} s   ({t_old / t_new:.1f}x)")

# %% [markdown]
# **Expected output** (timings depend on your machine)
#
# ```text
# cache matches full forward: True
# 200 tokens: no cache 0.66 s   with cache 0.23 s   (2.9x)
# ```
#
# The gain grows with length: without a cache, writing token n costs n steps of work.

# %% [markdown]
# ## 9. Test drive: one upgrade at a time
#
# Now the measured comparison. Each row adds one upgrade to the row above. Same data, same steps,
# same seed. The last column shows the cache memory per token while writing.

# %%
def modern(**switches):
    """A ModernGPT at the ablation size, with some switches changed."""
    torch.manual_seed(0)
    c = ModernConfig(vocab_size=2048, seq_len=128, d_model=128, n_layers=4, n_heads=4, **switches)
    return ModernGPT(c)


classic = dict(pos="learned", norm="layernorm", ffn="gelu")
test_drive("+ rotary positions", modern(**{**classic, "pos": "rope"}), 2048)
test_drive("+ RMSNorm", modern(ffn="gelu"), 2048)
test_drive("+ SwiGLU", modern(), 2048)
test_drive("+ grouped-query (2 kv)", modern(n_kv_heads=2), 1024)
test_drive("+ QK-norm", modern(n_kv_heads=2, qk_norm=True), 1024)
test_drive("latent attention (32)", modern(attention="mla", d_latent=32), 4 * 32 * 2)
test_drive("experts (4, top 2)", modern(n_kv_heads=2, n_experts=4, top_k=2), 1024)

# %% [markdown]
# **Expected output** (losses within about ±0.1; timings depend heavily on what else your laptop
# is doing)
#
# ```text
# + rotary positions       val loss 5.398     16,520 tok/s   1.05M params   2,048 B/token cache
# + RMSNorm                val loss 5.414     20,484 tok/s   1.05M params   2,048 B/token cache
# + SwiGLU                 val loss 5.463     26,366 tok/s   1.02M params   2,048 B/token cache
# + grouped-query (2 kv)   val loss 5.544     24,770 tok/s   0.95M params   1,024 B/token cache
# + QK-norm                val loss 5.494     18,115 tok/s   0.95M params   1,024 B/token cache
# latent attention (32)    val loss 4.959     62,108 tok/s   0.94M params     256 B/token cache
# experts (4, top 2)       val loss 5.436     29,071 tok/s   2.43M params   1,024 B/token cache
# ```
#
# The baseline ended at 5.788. How to read the table:
#
# - *Rotary positions* give the one clear gain: 5.79 down to 5.40.
# - *RMSNorm, SwiGLU, grouped queries and QK-norm* all land within ±0.15 of each other. We ran
#   grouped queries with two seeds and got 5.54 and 5.35, so these gaps are noise at this size.
#   Their benefits show up at scale: cheaper norms, stabler training, and a cache half the size.
# - *Latent attention* came out ahead on two seeds (4.96 and 5.02), with the smallest cache. Do
#   not over-read it. Its keys and values start near zero, because they are the product of two small
#   matrices, and that speeds up the first few hundred steps of a tiny model. At large scale,
#   DeepSeek reports quality close to standard attention, not far better.
# - *Experts* add parameters but did not help in 400 steps; they need more data to pay off.
#
# The lesson matters more than any row: **small, short runs can mislead.** Repeat each comparison
# with two or three seeds, train longer, and trust only gaps larger than the seed-to-seed spread.
# The full run in `expected/` repeats this at a larger size.

# %% [markdown]
# ## 10. The whole chapter in one command
#
# The function below trains the modern model from a config file. It goes into `summary.py`. The
# same work runs as `omni train pretrain-modern --config ...`. That stage also lives in this
# chapter, because Chapter 05's stage only knows the older model.

# %% tags=["export=omni/train/stages/pretrain_modern.py"]
import shutil

from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.text import TokenData
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.train.loop import train
from omni.train.stages.pretrain import prepared_data


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Tokenizer -> token shards -> ModernGPT -> train. Returns the training summary."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    tok = prepared_data(cfg, run_dir)  # Chapter 05's helper: reused when a run restarts
    cfg.model.vocab_size = tok.vocab_size
    model = ModernGPT(ModernConfig.from_config(cfg))
    summary = train(model, TokenData(run_dir / "data"), cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    print(f"checkpoint: {run_dir / 'checkpoints' / 'last'}")
    return summary

# %% [markdown]
# And the summary entry point, which calls that stage.

# %% tags=["summary"]
def main(argv=None):
    """Train the modern model from a config file; report how much the loss dropped."""
    import argparse

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.train.stages import pretrain_modern

    parser = argparse.ArgumentParser(description="Chapter 06: modern architecture")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    result = pretrain_modern.run(cfg, resume=resolve_resume(args.resume, cfg))
    drop = 1 - result["final_loss"] / result["first_loss"]
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f} "
          f"(dropped {drop:.0%}), validation {result['val_loss']:.2f}")

# %% [markdown]
# Run it here with the smoke config.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs"])

# %% [markdown]
# **Expected output** (losses within about 0.1)
#
# ```text
# step   1000 | loss 4.501 | lr 0.0005 | val_loss 4.66
# checkpoint: ../../runs/ch06-smoke/checkpoints/last
# loss 7.65 -> 4.50 (dropped 41%), validation 4.66
# ```
#
# Compare with Chapter 05's smoke run: same data, size and steps, a lower validation loss (4.66 vs
# 4.91).

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | Cached writing gives different text than a full pass | Wrong position offset for rotary embeddings | Pass the cache length as `pos`, and test cache against full forward |
# | Loss spikes in long runs | Attention scores grow too large | Turn on QK-norm |
# | One expert gets almost all tokens | Router collapse | Keep the load-balance loss; check expert usage counts |
# | Grouped-query model errors at build time | `n_heads` not divisible by `n_kv_heads` | Choose head counts that divide evenly |
# | A "better" upgrade wins by 0.005 | Noise at small scale | Repeat with more seeds or more steps before deciding |

# %% [markdown]
# ## Scale-up path
#
# - **At 10× the size:** the same upgrades hold. Keep QK-norm for stability, and use grouped-query
#   attention with 4 to 8 key-value heads.
# - **At 100× the size:** mixture-of-experts gives more knowledge per unit of compute. Experts then
#   spread over several GPUs (Chapter 10).
# - **For long contexts:** latent attention and grouped queries keep the cache small, and the cache
#   itself makes writing fast (Chapter 23).

# %% [markdown]
# ## Recap
#
# - Rotary positions encode relative distance and gave the clearest gain in our test drive.
# - RMSNorm and SwiGLU are small, cheap improvements used by nearly every modern model.
# - Grouped-query and latent attention shrink the cache that writing needs.
# - Mixture-of-experts adds parameters while each token pays for only a few experts.
# - Measure every change with the same data and steps, and repeat it with several seeds.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** compute the rotation speed of each pair in rotary embeddings.
# 2. **Core:** add a sliding window to grouped-query attention.
# 3. **Stretch:** add a shared expert that every token uses.
#
# ## Further reading
#
# - [Courses and books](../../docs/resources.md#1-courses-books-playbooks): the CS336 lectures on
#   architecture choices, and the bonus chapters of *Build a Large Language Model (From Scratch)*
#   on Llama and Qwen.
# - [Fully open recipes](../../docs/resources.md#3-fully-open-model-recipes-weights-data-code-logs):
#   OLMo and SmolLM, which publish every design decision.
# - [Core reading list](../../docs/resources.md#14-core-reading-list-in-order): the Llama 3 and
#   DeepSeek-V3 reports.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
