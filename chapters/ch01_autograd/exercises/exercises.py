# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 01 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the `Value` class from the chapter, and PyTorch for checking.

# %%
import math

import torch

from omni.autograd.value import Value

# %% [markdown]
# ## Exercise ch01.e1 (warm-up): add a sigmoid
#
# The sigmoid squashes any number into the range 0 to 1: s(x) = 1 / (1 + e^(−x)). Its derivative
# is s(x) · (1 − s(x)). Return a new `Value` and give it a `_backward` that uses this rule.

# %%
def sigmoid(x):
    """Return sigmoid(x) as a Value with a correct _backward."""
    raise NotImplementedError("TODO: compute s, create the output Value, set its _backward")

# %% [markdown]
# ## Exercise ch01.e2 (core): the softmax and cross-entropy gradient
#
# A classifier turns scores (logits) into probabilities with softmax, then takes the loss
# −ln(p[target]). The gradient of that loss with respect to each logit has a famous simple form.
# Work it out, then return it as a list. Hint: it involves the probabilities and the target.

# %%
def cross_entropy_grad(logits, target):
    """Gradient of -ln(softmax(logits)[target]) with respect to each logit."""
    raise NotImplementedError("TODO: compute softmax, then the gradient")

# %% [markdown]
# ## Exercise ch01.e3 (stretch): a numerical gradient checker
#
# Write a function that estimates the gradient of any scalar function by nudging each entry of a
# tensor. Use the central difference (f(x + h) − f(x − h)) / 2h. It is more accurate than the
# one-sided nudge from the chapter.

# %%
def numerical_grad(fn, x, h=1e-5):
    """Estimate d fn(x) / dx for a 1-D float64 tensor x, one entry at a time."""
    raise NotImplementedError("TODO: nudge each entry up and down")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        v = Value(0.7)
        out = e1(v)
        out.backward()
        s = 1 / (1 + math.exp(-0.7))
        results["e1"] = abs(out.data - s) < 1e-9 and abs(v.grad - s * (1 - s)) < 1e-9
    except NotImplementedError:
        results["e1"] = None
    try:
        logits = torch.tensor([2.0, -1.0, 0.5], dtype=torch.float64, requires_grad=True)
        torch.nn.functional.cross_entropy(logits[None], torch.tensor([2])).backward()
        mine = torch.tensor(e2([2.0, -1.0, 0.5], 2), dtype=torch.float64)
        results["e2"] = torch.allclose(mine, logits.grad, atol=1e-9)
    except NotImplementedError:
        results["e2"] = None
    try:
        x = torch.tensor([0.3, -1.2, 2.0], dtype=torch.float64, requires_grad=True)
        def fn(t):
            """A small test function."""
            return (t.sin() * t).sum()
        fn(x).backward()
        results["e3"] = torch.allclose(e3(fn, x.detach()), x.grad, atol=1e-6)
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(sigmoid, cross_entropy_grad, numerical_grad)
