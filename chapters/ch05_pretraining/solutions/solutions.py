# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 05 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the helpers and the checks from the exercises file.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks, tiny_batch, tiny_model  # noqa: E402

# %% [markdown]
# ## ch05.e1: learning rates
#
# A sensible rate (0.003) memorizes the repeating sequence: the loss ends near 0.2. A tiny rate
# (0.00001) barely moves from ln(20) ≈ 3.0. A rate of 5.0 throws the weights around so hard that the
# loss explodes, sometimes all the way to nan. Always try a few rates on a small run first.

# %%
def final_loss_at(lr, steps=50):
    """Final training loss after `steps` AdamW updates at learning rate `lr`."""
    import torch

    model, (x, y) = tiny_model(), tiny_batch()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item()

# %% [markdown]
# ## ch05.e2: gradient accumulation
#
# The loss is a mean over tokens. Two halves, each divided by 2, add up to the mean over all 8
# rows. So the summed gradients equal the big batch's gradients, up to rounding.

# %%
def two_ways_of_gradients():
    """Return (big_batch_grads, accumulated_grads), one tensor per parameter each."""
    x, y = tiny_batch()
    model = tiny_model()
    model(x, y)[1].backward()
    big = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    for half in (slice(0, 4), slice(4, 8)):
        (model(x[half], y[half])[1] / 2).backward()
    return big, [p.grad.clone() for p in model.parameters()]

# %% [markdown]
# ## ch05.e3: early stopping
#
# Remember the best loss so far and how many evaluations ago it happened. Once that count reaches
# `patience`, stop. In the check curve, the best is 2.4 at index 2; three evaluations later, at
# index 5, it still has not improved.

# %%
def early_stop_index(val_losses, patience=3):
    """Index of the evaluation at which to stop, or None."""
    best, since = float("inf"), 0
    for i, loss in enumerate(val_losses):
        if loss < best:
            best, since = loss, 0
        else:
            since += 1
            if since >= patience:
                return i
    return None

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(final_loss_at, two_ways_of_gradients, early_stop_index)
