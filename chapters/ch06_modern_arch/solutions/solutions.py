# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 06 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the imports and the checks from the exercises file.

# %%
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

from omni.nn.modern.gqa import causal_offset_mask  # noqa: E402
from omni.nn.modern.moe import MoE  # noqa: E402
from omni.nn.modern.swiglu import SwiGLU  # noqa: E402

# %% [markdown]
# ## ch06.e1: rotation periods
#
# The first pair spins once every 2π ≈ 6.3 positions, so it tracks the nearest words. The last pair
# of an 8-wide head needs about 6.3 × 10000^0.75 ≈ 6,283 positions for one turn. Slow pairs can
# tell apart words that are thousands of tokens apart.

# %%
def rope_periods(head_dim, base=10000.0):
    """List of full-turn periods, in positions, for each of the head_dim // 2 pairs."""
    return [2 * math.pi / base ** (-2 * i / head_dim) for i in range(head_dim // 2)]

# %% [markdown]
# ## ch06.e2: sliding window
#
# Keep the causal mask, and also require that the key is fewer than `window` positions behind.
# With a cache, new token i sits at position total − new + i, which is what the second line uses.

# %%
def sliding_window_mask(new, total, window):
    """Bool (new, total): causal, and at most `window` positions back (itself included)."""
    import torch

    query_pos = torch.arange(total - new, total)[:, None]
    key_pos = torch.arange(total)[None, :]
    return causal_offset_mask(new, total) & (query_pos - key_pos < window)

# %% [markdown]
# ## ch06.e3: a shared expert
#
# The shared expert learns what every token needs, so the routed experts can specialize. It adds
# compute for every token, which is why it is usually one expert and not many.

# %%
class SharedExpertMoE(MoE):
    """MoE plus one always-on SwiGLU expert."""

    def __init__(self, d_model, hidden, n_experts, top_k):
        super().__init__(d_model, hidden, n_experts, top_k)
        self.shared = SwiGLU(d_model, hidden)

    def forward(self, x):
        """Routed experts plus the shared expert."""
        routed, aux = super().forward(x)
        return routed + self.shared(x), aux

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(rope_periods, sliding_window_mask, SharedExpertMoE)
