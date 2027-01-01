# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 06 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the modern building blocks from the chapter.

# %%
import math

import torch

from omni.nn.modern.gqa import GroupedQueryAttention, causal_offset_mask  # noqa: F401
from omni.nn.modern.moe import MoE
from omni.nn.modern.swiglu import SwiGLU

# %% [markdown]
# ## Exercise ch06.e1 (warm-up): how fast does each pair spin?
#
# Rotary embeddings turn pair i by an angle of position × θᵢ, with θᵢ = base^(−2i/d). Return the
# **period** of each pair: how many positions it takes to turn a full circle (2π / θᵢ).

# %%
def rope_periods(head_dim, base=10000.0):
    """List of full-turn periods, in positions, for each of the head_dim // 2 pairs."""
    raise NotImplementedError("TODO: compute theta for each pair, then 2 * pi / theta")

# %% [markdown]
# ## Exercise ch06.e2 (core): a sliding window
#
# Some models let each token see only the last `window` tokens, itself included. Return a bool
# mask of shape (new, total) that keeps the causal rule and also the window. Pass it to
# `GroupedQueryAttention(..., mask=...)`.

# %%
def sliding_window_mask(new, total, window):
    """Bool (new, total): causal, and at most `window` positions back (itself included)."""
    raise NotImplementedError("TODO: start from causal_offset_mask, then cut far positions")

# %% [markdown]
# ## Exercise ch06.e3 (stretch): a shared expert
#
# DeepSeek's mixture-of-experts adds one **shared expert** that every token uses, next to the
# routed ones. Build it: return the routed output plus the shared expert's output, and pass the
# load-balance loss through unchanged.

# %%
class SharedExpertMoE(MoE):
    """MoE plus one always-on SwiGLU expert."""

    def __init__(self, d_model, hidden, n_experts, top_k):
        super().__init__(d_model, hidden, n_experts, top_k)
        raise NotImplementedError("TODO: create self.shared, a SwiGLU block")

    def forward(self, x):
        """Routed experts plus the shared expert."""
        raise NotImplementedError("TODO: call MoE.forward, then add self.shared(x)")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        periods = e1(8)
        results["e1"] = (len(periods) == 4 and abs(periods[0] - 2 * math.pi) < 1e-6
                         and abs(periods[-1] - 2 * math.pi * 10000 ** 0.75) < 1e-3)
    except NotImplementedError:
        results["e1"] = None
    try:
        expected = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]).bool()
        torch.manual_seed(0)
        attn = GroupedQueryAttention(16, n_heads=4, n_kv_heads=2)
        x = torch.randn(1, 6, 16)
        far = x.clone()
        far[0, 0] += 10.0  # token 0 is outside token 5's window of 3
        mask = e2(6, 6, 3)
        same = torch.allclose(attn(x, mask=mask)[0][0, 5], attn(far, mask=mask)[0][0, 5], atol=1e-5)
        results["e2"] = torch.equal(e2(4, 4, 2), expected) and same
    except NotImplementedError:
        results["e2"] = None
    try:
        torch.manual_seed(0)
        moe = e3(16, 32, 4, 2)
        x = torch.randn(2, 5, 16)
        out, aux = moe(x)
        moe.shared.down.weight.data.zero_()
        plain, _ = MoE.forward(moe, x)
        results["e3"] = (isinstance(moe.shared, SwiGLU) and out.shape == x.shape
                         and torch.allclose(moe(x)[0], plain, atol=1e-6) and aux.dim() == 0)
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(rope_periods, sliding_window_mask, SharedExpertMoE)
