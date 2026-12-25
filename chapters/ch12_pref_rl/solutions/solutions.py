# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 12 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

from omni.train.rewards import math_reward  # noqa: E402

# %% [markdown]
# ## ch12.e1: where the answers part ways
#
# In the chapter's pairs, the first difference is usually the result digit: "7 + 5 = 12" against
# "7 + 5 = 13". Every token before it appears in both answers, so the push up and push down of
# direct preference optimization (DPO) cancel there. Only the tokens from the difference on carry signal.

# %%
def first_difference(chosen, rejected):
    """Index of the first position where two token lists differ."""
    for i, (a, b) in enumerate(zip(chosen, rejected, strict=False)):
        if a != b:
            return i
    return min(len(chosen), len(rejected))

# %% [markdown]
# ## ch12.e2: a length penalty
#
# A penalty only past a limit leaves normal answers alone. Keep the weight small next to the
# correctness reward: a large one teaches the model that stopping early beats being right.

# %%
def length_penalized(text, gold, n_tokens, limit=12, weight=0.05):
    """math_reward minus weight per token over the limit."""
    return math_reward(text, gold) - weight * max(0, n_tokens - limit)

# %% [markdown]
# ## ch12.e3: GSPO
#
# The mean of the log-ratio over an answer's tokens is the log of their geometric mean, so one long
# answer cannot get an extreme ratio from a single token. Here answer 1's ratio is exp(0.5) ≈ 1.65,
# clipped to 1.2 because its advantage is positive; answer 2's ratio is 1. The loss is
# −(1.2 × 1 + 1 × (−1)) / 2 = −0.1.

# %%
def gspo_loss(logp, old_logp, adv, mask, clip=0.2):
    """Sequence-level clipped policy loss; logp, old_logp and mask are (N, T), adv is (N,)."""
    mean_log_ratio = ((logp - old_logp) * mask).sum(dim=1) / mask.sum(dim=1)
    ratio = torch.exp(mean_log_ratio)
    gain = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    return -gain.mean()

# %% [markdown]
# Run the checks on the three answers.

# %%
run_checks(first_difference, length_penalized, gspo_loss)
