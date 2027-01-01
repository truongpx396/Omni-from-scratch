# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 09 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the fitting tools from the chapter.

# %%
import math

import numpy as np

from omni.scaling.laws import fit_power_law, predict

# %% [markdown]
# ## Exercise ch09.e1 (warm-up): read a scaling law
#
# A fitted law is loss = E + A × C^(−α). Return two numbers: the loss at `compute`, and the
# compute needed to reach `target` loss. Use only the formula, not the library helpers.

# %%
def read_law(fit, compute, target):
    """Return (loss at `compute`, compute needed for `target` loss)."""
    raise NotImplementedError("TODO: apply the formula, then solve it for C")

# %% [markdown]
# ## Exercise ch09.e2 (core): fit a power law yourself
#
# Without a floor (E = 0), the law is a straight line in log-log space: log(loss) = log(A) − α ×
# log(C). Fit that line with `np.polyfit` and return (A, α).

# %%
def fit_pure_power(compute, loss):
    """Return (A, alpha) of loss = A * compute^(-alpha), fitted in log-log space."""
    raise NotImplementedError("TODO: polyfit log(loss) against log(compute), degree 1")

# %% [markdown]
# ## Exercise ch09.e3 (stretch): how much is repeated data worth?
#
# With only U unique tokens, you can train for several epochs. Each repeat is worth less than new
# data. A study of data-constrained scaling (Muennighoff and others, 2023) found a simple rule.
# The repeats count as U × R* × (1 − e^(−R / R*)) extra tokens, where R = epochs − 1 and R* ≈ 15.4.
# Return the effective number of tokens.

# %%
def effective_tokens(unique, epochs, r_star=15.4):
    """Tokens of new data that `epochs` passes over `unique` tokens are worth."""
    raise NotImplementedError("TODO: unique tokens plus the discounted repeats")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        loss, needed = e1({"E": 2.0, "A": 100.0, "alpha": 0.2}, 1e10, 2.63)
        results["e1"] = math.isclose(loss, 3.0, rel_tol=1e-9) and 0.95e11 < needed < 1.05e11
    except NotImplementedError:
        results["e1"] = None
    try:
        compute = np.logspace(10, 13, 6)
        a, alpha = e2(compute, predict({"E": 0.0, "A": 25.0, "alpha": 0.06}, compute))
        rows_c = [1.28e10, 9.25e10, 3.43e11, 1.47e12, 4.27e12]
        rows_l = [6.027, 5.424, 4.991, 4.535, 4.040]
        mine, full = e2(rows_c, rows_l), fit_power_law(rows_c, rows_l)
        same_law = math.isclose(a, 25.0, rel_tol=1e-6) and math.isclose(alpha, 0.06, rel_tol=1e-6)
        agrees = full["E"] > 0.01 or math.isclose(mine[1], full["alpha"], rel_tol=1e-3)
        results["e2"] = same_law and agrees
    except NotImplementedError:
        results["e2"] = None
    try:
        u = 1e9
        results["e3"] = (e3(u, 1) == u and 3.7 * u < e3(u, 4) < 3.75 * u
                         and e3(u, 40) < e3(u, 100) < u * (1 + 15.4))
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(read_law, fit_pure_power, effective_tokens)
