# GENERATED from chapters/ch04_gpt/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch04_gpt (see its README for the explanation)."""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.nn.attention import MultiHeadAttention


@dataclass
class GPTConfig:
    """Shape of a GPT model. The defaults are GPT-2 small (124M parameters)."""

    vocab_size: int = 50257
    seq_len: int = 1024  # longest context the model can read
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    dropout: float = 0.0
    fused_attention: bool = True  # PyTorch's fast kernel; same math as ours

    @classmethod
    def from_config(cls, cfg):
        """Build from an omni stage config (model.* and data.seq_len)."""
        m = cfg.model
        return cls(m.vocab_size, cfg.data.seq_len, m.d_model, m.n_layers, m.n_heads, m.dropout,
                   cfg.precision.attention == "sdpa")


class MLP(nn.Module):
    """Feed-forward block: widen 4x, GELU, narrow back."""

    def __init__(self, c):
        super().__init__()
        self.fc = nn.Linear(c.d_model, 4 * c.d_model)
        self.proj = nn.Linear(4 * c.d_model, c.d_model)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        """Widen, apply GELU, narrow, drop out."""
        return self.drop(self.proj(F.gelu(self.fc(x), approximate="tanh")))


class Block(nn.Module):
    """Pre-norm transformer block: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, c):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d_model)
        self.attn = MultiHeadAttention(c.d_model, c.n_heads, c.dropout, causal=True,
                                       fused=c.fused_attention)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.mlp = MLP(c)

    def forward(self, x):
        """Attention, then feed-forward, each added back to x."""
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    """Embeddings, a stack of blocks, a final norm, and a head tied to the token embeddings."""

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.pos_emb = nn.Embedding(c.seq_len, c.d_model)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying: one table for reading and writing
        self.apply(self._init_weights)

    def forward(self, idx, targets=None):
        """idx: (batch, tokens) ids -> (logits, loss). Loss is None without targets."""
        positions = torch.arange(idx.shape[1], device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def _init_weights(self, module):
    """GPT-2 style start: normal(0, 0.02); residual output layers scaled by 1/sqrt(2 * layers)."""
    if isinstance(module, nn.Linear):
        std = 0.02
        if module in {b.attn.out for b in self.blocks} | {b.mlp.proj for b in self.blocks}:
            std /= math.sqrt(2 * self.config.n_layers)
        nn.init.normal_(module.weight, 0.0, std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, 0.0, 0.02)


GPT._init_weights = _init_weights


def param_count(c):
    """Number of parameters from the formula (tied output layer counted once)."""
    d = c.d_model
    return c.vocab_size * d + c.seq_len * d + c.n_layers * (12 * d * d + 13 * d) + 2 * d


def flops_per_token(c, training=True):
    """Matmul FLOPs per token: 2 per weight, plus attention; training costs 3x the forward pass."""
    weights = c.n_layers * 12 * c.d_model * c.d_model + c.vocab_size * c.d_model
    forward = 2 * weights + 4 * c.n_layers * c.d_model * c.seq_len
    return 3 * forward if training else forward


@torch.no_grad()
def load_gpt2_state_dict(model, sd):
    """Copy a Hugging Face GPT2LMHeadModel state_dict into our GPT (same shapes as GPT-2)."""
    model.tok_emb.weight.copy_(sd["transformer.wte.weight"])
    model.pos_emb.weight.copy_(sd["transformer.wpe.weight"])
    for i, b in enumerate(model.blocks):
        p = f"transformer.h.{i}."
        pairs = [(b.ln1, "ln_1", False), (b.ln2, "ln_2", False), (b.attn.qkv, "attn.c_attn", True),
                 (b.attn.out, "attn.c_proj", True), (b.mlp.fc, "mlp.c_fc", True),
                 (b.mlp.proj, "mlp.c_proj", True)]
        for layer, name, transpose in pairs:
            w = sd[p + name + ".weight"]
            layer.weight.copy_(w.T if transpose else w)
            layer.bias.copy_(sd[p + name + ".bias"])
    model.ln_f.weight.copy_(sd["transformer.ln_f.weight"])
    model.ln_f.bias.copy_(sd["transformer.ln_f.bias"])
