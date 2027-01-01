# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 19 solutions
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

# %% [markdown]
# ## ch19.e1: one trajectory
#
# Plotting these points for many starting points shows the flow: noise points glide along almost
# straight lines toward the data, because flow matching trains on straight lines.

# %%
def trajectory(velocity_fn, x0, steps):
    """[x at t = 0, x after step 1, ..., x at t = 1]."""
    points, x = [x0], x0
    for i in range(steps):
        x = x + velocity_fn(x, torch.full((x.shape[0],), i / steps)) / steps
        points.append(x)
    return points

# %% [markdown]
# ## ch19.e2: steps and error
#
# One step lands at 2 instead of e ≈ 2.718; ten steps at about 2.594; a hundred at about 2.705.
# The error shrinks roughly in proportion to 1 / steps. Learned flows are close to straight, so 20
# to 50 steps are usually enough; curved flows need more, or a better integrator.

# %%
def euler_error(x0, steps):
    """|Euler endpoint - x0 * e| for the velocity field v(x) = x."""
    x = x0
    for _ in range(steps):
        x = x + x / steps
    return abs(x - x0 * math.e)

# %% [markdown]
# ## ch19.e3: editing
#
# With a trained model, pass the new caption's guided velocity to `flow_from`. Low strength keeps
# the layout and changes details; high strength follows the new caption more and the old image less.

# %%
def noised(latents, strength, noise):
    """(x at t0, t0): t0 = 1 - strength, x = (1 - t0) * noise + t0 * latents."""
    t0 = 1.0 - strength
    return (1 - t0) * noise + t0 * latents, t0


def flow_from(velocity_fn, x, t0, steps):
    """Euler steps from time t0 to 1."""
    dt = (1 - t0) / steps
    for i in range(steps):
        x = x + velocity_fn(x, torch.full((x.shape[0],), t0 + i * dt)) * dt
    return x

# %% [markdown]
# Run the checks on the three answers.

# %%
run_checks(trajectory, euler_error, (noised, flow_from))
