# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 19 exercises
#
# Fill in each `TODO`. Then run this file. Each check prints "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: only PyTorch and math are needed.

# %%
import math

import torch

# %% [markdown]
# ## Exercise ch19.e1 (warm-up): trace one sample
#
# Follow a velocity field from a starting point with Euler steps, from t = 0 to t = 1. Return every
# point visited, including the start: steps + 1 points of shape (B, D) each.

# %%
def trajectory(velocity_fn, x0, steps):
    """[x at t = 0, x after step 1, ..., x at t = 1]."""
    raise NotImplementedError("TODO: x = x + velocity_fn(x, t) / steps, recording each x")

# %% [markdown]
# ## Exercise ch19.e2 (core): how many sampling steps?
#
# Euler steps cut corners when the velocity changes along the path. On the field v(x) = x, the
# exact path from x0 ends at x0 × e. Return the absolute error of the Euler endpoint for a given
# number of steps. Then see how fast it shrinks: more steps cost more time, and real samplers trade
# the two.

# %%
def euler_error(x0, steps):
    """|Euler endpoint - x0 * e| for the velocity field v(x) = x."""
    raise NotImplementedError("TODO: run Euler on v(x) = x, compare with x0 * math.e")

# %% [markdown]
# ## Exercise ch19.e3 (stretch): edit instead of draw
#
# To edit an image, do not start from pure noise. Mix the image's latents with noise to reach time
# t0 = 1 - strength on the straight line, then follow the velocity from t0 to 1 toward a new
# caption. Strength 0 keeps the image; strength 1 draws from scratch. Write both halves.

# %%
def noised(latents, strength, noise):
    """(x at t0, t0): t0 = 1 - strength, x = (1 - t0) * noise + t0 * latents."""
    raise NotImplementedError("TODO: the point on the line at time t0")


def flow_from(velocity_fn, x, t0, steps):
    """Euler steps from time t0 to 1."""
    raise NotImplementedError("TODO: steps equal steps of size (1 - t0) / steps")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def check_trajectory(fn):
    """A constant velocity (1, 0) from the origin: 5 points, a quarter apart."""
    pts = fn(lambda x, t: torch.tensor([[1.0, 0.0]]), torch.zeros(1, 2), 4)
    return (len(pts) == 5 and torch.allclose(pts[-1], torch.tensor([[1.0, 0.0]]))
            and torch.allclose(pts[1], torch.tensor([[0.25, 0.0]])))


def check_edit(noised_fn, flow_fn):
    """Strength 0 changes nothing; a constant velocity moves by (1 - t0) * v."""
    latents, noise = torch.ones(2, 3), torch.zeros(2, 3)
    x, t0 = noised_fn(latents, 0.0, noise)
    same = torch.equal(x, latents) and t0 == 1.0
    x, t0 = noised_fn(latents, 0.25, noise)
    moved = flow_fn(lambda x, t: torch.full_like(x, 2.0), x, t0, 5)
    return same and torch.allclose(x, 0.75 * latents) and torch.allclose(moved, x + 0.5)


def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    tests = {
        "e1": lambda: check_trajectory(e1),
        "e2": lambda: (math.isclose(e2(1.0, 1), math.e - 2, rel_tol=1e-6)
                       and e2(1.0, 100) < e2(1.0, 10) < e2(1.0, 1)),
        "e3": lambda: check_edit(*e3),
    }
    results = {}
    for name, check in tests.items():
        try:
            results[name] = check()
        except NotImplementedError:
            results[name] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(trajectory, euler_error, (noised, flow_from))
