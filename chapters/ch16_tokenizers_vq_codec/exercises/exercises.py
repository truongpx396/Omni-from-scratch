# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 16 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the quantizer tools from the chapter.

# %%
import math

import torch
import torch.nn.functional as F

from omni.tokenizers.vq import VectorQuantizer, codebook_usage

# %% [markdown]
# ## Exercise ch16.e1 (warm-up): bitrate and sequence length
#
# For a codec with the given frame rate, codebooks per frame and codebook size, return
# (bits per second, tokens for `seconds` of audio). Count one token per codebook per frame.

# %%
def codec_budget(frame_rate, n_codebooks, codebook_size, seconds):
    """(bits per second, tokens for seconds of audio)."""
    raise NotImplementedError("TODO: codebooks x log2(size) x frame rate; frames x codebooks")

# %% [markdown]
# ## Exercise ch16.e2 (core): bring dead codes back to life
#
# The quantizer below has restarts switched off (`dead_below=0`) and starts far from the data, so
# most entries die. Write `revive`: replace every entry whose `count` is below `min_count` with a
# randomly chosen input vector, and reset its `total` and `count` to match. Then training again
# should use much more of the codebook.

# %%
def revive(vq, inputs, min_count=0.1):
    """Restart rarely used entries of vq on random rows of inputs (N, dim); return how many."""
    raise NotImplementedError("TODO: find entries with count < min_count and overwrite them")

# %% [markdown]
# ## Exercise ch16.e3 (stretch): semantic distillation
#
# Mimi trains its first codebook to carry meaning: a small projection of the first codebook's
# vectors must match a speech encoder's features (the **teacher**). Write the loss: one minus the
# mean cosine similarity between `projection(first)` and `teacher`, both (B, T, d).

# %%
def distillation_loss(first, teacher, projection):
    """1 - mean cosine similarity between projection(first) and teacher features."""
    raise NotImplementedError("TODO: F.cosine_similarity over the last dimension, then the mean")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def check_revive(revive_fn):
    """True if reviving lifts codebook use of a badly started quantizer above 80%."""
    torch.manual_seed(0)
    data = torch.randn(4096, 8)
    vq = VectorQuantizer(64, 8, decay=0.5, dead_below=0.0)  # counts fade fast; no auto-restarts
    vq.ready.fill_(True)
    vq.codebook.copy_(torch.randn(64, 8) * 0.1 + 5)  # far from the data
    vq.total.copy_(vq.codebook)
    for _ in range(5):
        vq(data)
    before = codebook_usage(vq(data)[1], 64)[0]
    revived = revive_fn(vq, data)
    for _ in range(5):
        vq(data)
    return revived > 0 and codebook_usage(vq(data)[1], 64)[0] > 0.8 > before

# %% [markdown]
# The checks for all three exercises.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        results["e1"] = (e1(12.5, 8, 1024, 60) == (1000.0, 6000)
                         and e1(75, 8, 1024, 1) == (6000.0, 600))
    except NotImplementedError:
        results["e1"] = None
    try:
        results["e2"] = check_revive(e2)
    except NotImplementedError:
        results["e2"] = None
    try:
        torch.manual_seed(0)
        first, teacher = torch.randn(2, 5, 8), torch.randn(2, 5, 4)
        projection = torch.nn.Linear(8, 4)
        loss = e3(first, teacher, projection)
        expected = 1 - F.cosine_similarity(projection(first), teacher, dim=-1).mean()
        same = e3(teacher, teacher, torch.nn.Identity())
        results["e3"] = (math.isclose(loss.item(), expected.item(), rel_tol=1e-6)
                         and abs(same.item()) < 1e-6 and loss.requires_grad)
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(codec_budget, revive, distillation_loss)
