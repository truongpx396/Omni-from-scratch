# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 01 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

from omni.autograd.value import Value  # noqa: E402

# %% [markdown]
# ## ch01.e1: sigmoid
#
# Compute s once in the forward pass. The backward pass reuses it: s · (1 − s) times the output's
# gradient. Remember `+=`, in case x is used elsewhere too.

# %%
def sigmoid(x):
    """Return sigmoid(x) as a Value with a correct _backward."""
    s = 1 / (1 + math.exp(-x.data))
    out = Value(s, (x,), "sigmoid")

    def _backward():
        """Local derivative s * (1 - s), times the output's gradient."""
        x.grad += s * (1 - s) * out.grad

    out._backward = _backward
    return out

# %% [markdown]
# ## ch01.e2: softmax and cross-entropy
#
# The gradient is the probabilities minus a one-hot vector for the target: p − y. The model is
# pushed up on the right class and down on every other class, in proportion to its confidence.

# %%
def cross_entropy_grad(logits, target):
    """Gradient of -ln(softmax(logits)[target]) with respect to each logit."""
    biggest = max(logits)  # subtract the max for numerical safety; it does not change softmax
    exps = [math.exp(z - biggest) for z in logits]
    total = sum(exps)
    return [e / total - (1.0 if i == target else 0.0) for i, e in enumerate(exps)]

# %% [markdown]
# ## ch01.e3: numerical gradient checker
#
# Nudge one entry up and down by h, measure the change, and divide by 2h. The central difference
# cancels the first error term, so it is far more accurate than a one-sided nudge.

# %%
def numerical_grad(fn, x, h=1e-5):
    """Estimate d fn(x) / dx for a 1-D float64 tensor x, one entry at a time."""
    grad = torch.zeros_like(x)
    for i in range(x.numel()):
        up, down = x.clone(), x.clone()
        up[i] += h
        down[i] -= h
        grad[i] = (fn(up) - fn(down)) / (2 * h)
    return grad

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(sigmoid, cross_entropy_grad, numerical_grad)
