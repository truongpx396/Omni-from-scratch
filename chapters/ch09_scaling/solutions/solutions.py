# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 09 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

# %% [markdown]
# ## ch09.e1: reading a law
#
# Forward is the formula itself. Backward, subtract the floor, divide by A, and undo the power:
# C = ((target − E) / A)^(−1/α). With E = 2, A = 100 and α = 0.2, the loss at 10¹⁰ is 3. Reaching
# 2.63 takes about 10¹¹, ten times more: the hand example from the chapter, run backwards.

# %%
def read_law(fit, compute, target):
    """Return (loss at `compute`, compute needed for `target` loss)."""
    loss = fit["E"] + fit["A"] * compute ** -fit["alpha"]
    needed = ((target - fit["E"]) / fit["A"]) ** (-1 / fit["alpha"])
    return loss, needed


print(read_law({"E": 2.0, "A": 100.0, "alpha": 0.2}, 1e10, 2.63))

# %% [markdown]
# ## ch09.e2: a straight line in log-log space
#
# The slope of the line is −α and its intercept is log(A). On the chapter's sweep, the full fit
# also found E = 0, so both fits agree. When the floor matters, the straight line bends the curve
# the wrong way at large compute, and its predictions drift too low.

# %%
def fit_pure_power(compute, loss):
    """Return (A, alpha) of loss = A * compute^(-alpha), fitted in log-log space."""
    slope, intercept = np.polyfit(np.log(compute), np.log(loss), 1)
    return float(np.exp(intercept)), float(-slope)


print(fit_pure_power([1.28e10, 9.25e10, 3.43e11, 1.47e12, 4.27e12],
                     [6.027, 5.424, 4.991, 4.535, 4.040]))

# %% [markdown]
# ## ch09.e3: repeated data
#
# Four epochs are worth about 3.7 epochs of new data: repeating a few times costs little. Forty
# epochs are worth only about 15. However often you repeat, the value never passes U × (1 + R*),
# about 16 epochs of new data.

# %%
def effective_tokens(unique, epochs, r_star=15.4):
    """Tokens of new data that `epochs` passes over `unique` tokens are worth."""
    repeats = epochs - 1
    return unique + unique * r_star * (1 - math.exp(-repeats / r_star))


for n in (1, 2, 4, 10, 40):
    print(f"{n:3d} epochs are worth {effective_tokens(1.0, n):5.2f} epochs of new data")

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(read_law, fit_pure_power, effective_tokens)
