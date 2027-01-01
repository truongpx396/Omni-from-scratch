# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 05 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: a tiny model and data that learn in seconds.

# %%
import torch

from omni.nn.gpt import GPT, GPTConfig


def tiny_model():
    """The same tiny GPT every time."""
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=20, seq_len=16, d_model=32, n_layers=2, n_heads=4))


def tiny_batch():
    """A repeating sequence 0..19, which a model can learn quickly."""
    seq = torch.arange(17) % 20
    return seq[:-1].repeat(8, 1), seq[1:].repeat(8, 1)

# %% [markdown]
# ## Exercise ch05.e1 (warm-up): try learning rates
#
# Train a fresh `tiny_model()` on `tiny_batch()` for 50 AdamW steps at the given learning rate.
# Return the final loss. The check tries three rates: far too small, sensible, and far too large.

# %%
def final_loss_at(lr, steps=50):
    """Final training loss after `steps` AdamW updates at learning rate `lr`."""
    raise NotImplementedError("TODO: a small training loop")

# %% [markdown]
# ## Exercise ch05.e2 (core): accumulation equals one big batch
#
# Compute the gradients two ways and return both as lists of tensors:
#
# 1. one backward pass on the whole batch of 8;
# 2. two backward passes on halves of 4, each loss divided by 2, adding up.

# %%
def two_ways_of_gradients():
    """Return (big_batch_grads, accumulated_grads), one tensor per parameter each."""
    raise NotImplementedError("TODO: backward on the full batch, then on two halves")

# %% [markdown]
# ## Exercise ch05.e3 (stretch): early stopping
#
# Given validation losses, one per evaluation, return the index where training should stop: the
# first evaluation after which the loss failed to improve for `patience` evaluations in a row.
# Return None if that never happens.

# %%
def early_stop_index(val_losses, patience=3):
    """Index of the evaluation at which to stop, or None."""
    raise NotImplementedError("TODO: track the best loss and how long since it improved")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        # A diverging run may end at nan, and every comparison with nan is False, hence `not`.
        results["e1"] = e1(3e-3) < 0.5 < e1(1e-5) and not e1(5.0) < 0.5
    except NotImplementedError:
        results["e1"] = None
    try:
        big, acc = e2()
        results["e2"] = all(torch.allclose(a, b, atol=1e-6) for a, b in zip(big, acc, strict=True))
    except NotImplementedError:
        results["e2"] = None
    try:
        curve = [3.0, 2.5, 2.4, 2.45, 2.41, 2.43, 2.2]
        results["e3"] = e3(curve, 3) == 5 and e3(curve, 4) is None
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(final_loss_at, two_ways_of_gradients, early_stop_index)
