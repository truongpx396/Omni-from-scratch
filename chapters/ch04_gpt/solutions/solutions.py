# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 04 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

# %% [markdown]
# ## ch04.e1: parameters per block
#
# Attention has four d × d weights plus four biases. The feed-forward block has two d × 4d weights
# plus 5d biases. Two norms add 4d. Total: 12d² + 13d. For d = 768 that is 7,087,872.

# %%
def params_per_block(d_model):
    """Parameters added by one transformer block of width d_model."""
    return 12 * d_model * d_model + 13 * d_model

# %% [markdown]
# ## ch04.e2: repetition penalty
#
# Dividing a positive logit, or multiplying a negative one, always lowers it. We penalize each seen
# id once, even if it appeared several times, and clone first so the caller's tensor stays as is.

# %%
def apply_repetition_penalty(logits, seen_ids, penalty=1.3):
    """logits: (vocab,) tensor; seen_ids: list of ids already generated."""
    out = logits.clone()
    for i in set(seen_ids):
        out[i] = out[i] / penalty if out[i] > 0 else out[i] * penalty
    return out

# %% [markdown]
# ## ch04.e3: training memory
#
# Four numbers of 4 bytes each make 16 bytes per parameter. One billion parameters need 16 GB
# before counting activations. That is why big models train on several GPUs.

# %%
def training_memory_gb(n_params):
    """Weights + gradients + two AdamW moments, 4 bytes each, in GB."""
    return n_params * 4 * 4 / 1e9

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(params_per_block, apply_repetition_penalty, training_memory_gb)
