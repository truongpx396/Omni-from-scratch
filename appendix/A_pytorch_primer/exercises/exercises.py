# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Appendix A exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.

# %% [markdown]
# Setup: PyTorch.

# %%
import torch.nn as nn

# %% [markdown]
# ## Exercise appA.e1 (warm-up): count parameters by hand
#
# A layer `nn.Linear(n_in, n_out)` has a weight grid and a bias list. Return how many numbers it
# holds in total, using only arithmetic.

# %%
def linear_params(n_in, n_out):
    """Number of parameters in nn.Linear(n_in, n_out), worked out by hand."""
    raise NotImplementedError("TODO: weights plus biases")

# %% [markdown]
# ## Exercise appA.e2 (core): learn a straight line
#
# Train `nn.Linear(1, 1)` so that it computes y = 3x − 1. Use x values from −2 to 2. Return the
# learned weight and bias as two floats.

# %%
def learn_line(steps=500):
    """Train nn.Linear(1, 1) on y = 3x - 1; return (weight, bias)."""
    raise NotImplementedError("TODO: data, a loss, an optimizer and a loop")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2):
    """Check both exercises and print a short report."""
    results = {}
    try:
        results["e1"] = e1(5, 3) == sum(p.numel() for p in nn.Linear(5, 3).parameters()) == 18
    except NotImplementedError:
        results["e1"] = None
    try:
        w, b = e2()
        results["e2"] = abs(w - 3) < 0.05 and abs(b + 1) < 0.05
    except NotImplementedError:
        results["e2"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(linear_params, learn_line)

