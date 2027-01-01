# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 20 solutions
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

# %% [markdown]
# ## ch20.e1: tokens per modality
#
# Run this on a few batches of each batcher: a clip of 8 frames plus 4 seconds of sound adds far
# more tokens than a question about one image. That is the gap exercise 2 corrects.

# %%
def token_counts(input_ids, placeholders, pad_id):
    """{"text": n, then one entry per modality in placeholders}."""
    counts = {name: int((input_ids == token).sum()) for name, token in placeholders.items()}
    real = int((input_ids != pad_id).sum())
    return {"text": real - sum(counts.values()), **counts}

# %% [markdown]
# ## ch20.e2: balance by tokens
#
# Equal token shares for text batches of 100 tokens and video batches of 1,000 need ten text
# batches for each video batch: weights 10/11 and 1/11.

# %%
def batch_weights(tokens_per_batch, token_share):
    """{modality: batch weight}: weight proportional to target token share / tokens per batch."""
    raw = {k: token_share[k] / tokens_per_batch[k] for k in token_share}
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}

# %% [markdown]
# ## ch20.e3: routing by hand
#
# Each token goes through exactly one copy, so the compute per token is the same as the shared
# model's; only the parameter count grows with the number of modalities.

# %%
def route_by_modality(x, modality, ffns):
    """Each token of x through ffns[its modality id]."""
    out = torch.zeros_like(x)
    for m, ffn in enumerate(ffns):
        mask = modality == m
        if mask.any():
            out[mask] = ffn(x[mask])
    return out

# %% [markdown]
# Run the checks on the three answers.

# %%
run_checks(token_counts, batch_weights, route_by_modality)
