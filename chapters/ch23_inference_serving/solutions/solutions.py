# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 23 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

from omni.infer.batching import Batcher  # noqa: E402

# %% [markdown]
# ## ch23.e1: throughput against batch size
#
# On a GPU, throughput grows almost in proportion to the batch until the chip is busy; then it
# flattens, and only latency grows. On a laptop CPU the curve flattens much sooner.

# %%
def throughput(model, prompts, sizes=(1, 2, 4), max_new_tokens=8):
    """{batch size: tokens per second} for the same prompts."""
    speeds = {}
    for size in sizes:
        batcher = Batcher(model, batch_size=size, max_new_tokens=max_new_tokens)
        for prompt in prompts:
            batcher.submit(prompt)
        speeds[size] = batcher.run()[1]
    return speeds

# %% [markdown]
# ## ch23.e2: keep the sink and the window
#
# The cache now holds at most sink + window positions, whatever the conversation's length. With
# rotary positions, the kept keys keep their original angles, so attention still sees how far back
# each one was.

# %%
def evict(keys, values, sink=4, window=16):
    """Keep the first sink and the last window positions of a (B, H, T, D) cache entry."""
    if keys.shape[2] <= sink + window:
        return keys, values
    keep = lambda t: torch.cat([t[:, :, :sink], t[:, :, -window:]], dim=2)  # noqa: E731
    return keep(keys), keep(values)

# %% [markdown]
# ## ch23.e3: the distillation loss
#
# The temperature spreads the target's probability over its second and third choices, which tells
# the draft much more than the single top token. The T² factor undoes the gradient shrinking that
# dividing the logits by T causes.

# %%
def distill_loss(draft_logits, target_logits, temperature=2.0):
    """T^2 * mean over positions of KL(softmax(target / T) || softmax(draft / T))."""
    t = temperature
    log_p = F.log_softmax(target_logits / t, dim=-1)
    log_q = F.log_softmax(draft_logits / t, dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    return t * t * kl.mean()

# %% [markdown]
# Run the checks on the three answers.

# %%
run_checks(throughput, evict, distill_loss)
