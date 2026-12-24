# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 03 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the tiny example and the checks from the exercises file.

# %%
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import WORDS, run_checks, weights  # noqa: E402

# %% [markdown]
# ## ch03.e1: who does "cat" listen to?
#
# Row 1 of the weights is [0.1554, 0.4223, 0.4223]. It is a tie between "cat" and "sat". Both
# vectors contain the [0, 1] part that "cat" is made of, so both get the same score of 1.

# %%
def most_attended_by_cat():
    """Return the set of words with the largest weight in the 'cat' row."""
    row = weights[1]
    return {WORDS[i] for i in range(len(WORDS)) if torch.isclose(row[i], row.max())}

# %% [markdown]
# ## ch03.e2: a sliding-window mask
#
# Start from the causal lower triangle. Then remove every word that is `w` or more steps back.
# `torch.triu(..., diagonal=-(w - 1))` keeps only the band near the diagonal.

# %%
def sliding_window_mask(n_tokens, w):
    """Return a bool (n_tokens, n_tokens) grid: True where 0 <= i - j < w."""
    causal = torch.ones(n_tokens, n_tokens, dtype=torch.bool).tril()
    return causal.triu(diagonal=-(w - 1))

# %% [markdown]
# ## ch03.e3: far-away words count less
#
# Build a grid of distances `i - j`. Multiply by the slope and subtract it from the scores.
# Future words still get minus infinity from the causal mask. A huge slope makes every past word
# lose, so each word keeps only its own value.

# %%
def attention_with_distance_penalty(q, k, v, slope):
    """Causal attention where each score is reduced by slope * (i - j)."""
    n = q.size(-2)
    pos = torch.arange(n)
    distance = (pos[:, None] - pos[None, :]).clamp(min=0).float()
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1)) - slope * distance
    causal = torch.ones(n, n, dtype=torch.bool).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(most_attended_by_cat, sliding_window_mask, attention_with_distance_penalty)
