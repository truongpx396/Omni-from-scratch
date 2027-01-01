# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 23 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the batcher, the cache and a small random model.

# %%
import math

import torch

from omni.infer.batching import Batcher  # noqa: F401
from omni.nn.modern.model import ModernConfig, ModernGPT

# %% [markdown]
# ## Exercise ch23.e1 (warm-up): throughput against batch size
#
# For each batch size, submit the same prompts to a `Batcher` and record its tokens per second.
# Return a dict {batch size: tokens per second}.

# %%
def throughput(model, prompts, sizes=(1, 2, 4), max_new_tokens=8):
    """{batch size: tokens per second} for the same prompts."""
    raise NotImplementedError("TODO: a Batcher per size; submit every prompt; run")

# %% [markdown]
# ## Exercise ch23.e2 (core): a cache eviction policy
#
# Long conversations outgrow memory. A simple policy keeps the first `sink` tokens (models lean on
# them heavily, StreamingLLM found) and the `window` most recent ones, and drops the middle. Write it
# for one layer's cache entry: keys and values of shape (B, heads, T, head_dim).

# %%
def evict(keys, values, sink=4, window=16):
    """Keep the first sink and the last window positions of a (B, H, T, D) cache entry."""
    raise NotImplementedError("TODO: nothing to drop if T <= sink + window; else concatenate")

# %% [markdown]
# ## Exercise ch23.e3 (stretch): a distillation loss for a draft model
#
# A draft model guesses well if it imitates the target. Train it on the target's soft predictions:
# the Kullback–Leibler divergence from the target's distribution to the draft's, both softened by a
# temperature T, and multiplied by T² so gradients keep their size. Average over positions.

# %%
def distill_loss(draft_logits, target_logits, temperature=2.0):
    """T^2 * mean over positions of KL(softmax(target / T) || softmax(draft / T))."""
    raise NotImplementedError("TODO: log_softmax of both, then the KL divergence")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def check_throughput(fn):
    """Every size gets a positive speed."""
    torch.manual_seed(0)
    model = ModernGPT(ModernConfig(vocab_size=50, seq_len=64, d_model=32, n_layers=1, n_heads=4))
    speeds = fn(model.eval(), [[1, 2, 3], [4, 5], [6, 7, 8, 9]], sizes=(1, 4))
    return set(speeds) == {1, 4} and all(v > 0 for v in speeds.values())

# %% [markdown]
# The other checks, and the function that runs them all.

# %%
def check_evict(fn):
    """Short caches stay; long ones keep the sink and the window, in order."""
    t = torch.arange(30.0).view(1, 1, 30, 1)
    k, v = fn(t, t + 100, sink=4, window=6)
    short = fn(t[:, :, :8], t[:, :, :8], sink=4, window=6)[0]
    expected = [0, 1, 2, 3, 24, 25, 26, 27, 28, 29]
    return k.flatten().tolist() == expected and torch.equal(v, k + 100) and short.shape[2] == 8


def check_distill(fn):
    """Zero for identical logits; matches a hand-computed two-class case."""
    same = torch.randn(2, 3, 5)
    draft, target = torch.tensor([[[0.0, 0.0]]]), torch.tensor([[[2.0, 0.0]]])
    p = torch.softmax(target / 2, -1)[0, 0]
    expected = 4 * float((p * (p / 0.5).log()).sum())
    return fn(same, same).abs() < 1e-6 and math.isclose(float(fn(draft, target)), expected,
                                                        rel_tol=1e-4)


def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    for name, check in [("e1", lambda: check_throughput(e1)), ("e2", lambda: check_evict(e2)),
                        ("e3", lambda: check_distill(e3))]:
        try:
            results[name] = check()
        except NotImplementedError:
            results[name] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(throughput, evict, distill_loss)
