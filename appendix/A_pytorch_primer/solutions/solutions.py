# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Appendix A solutions
#
# Worked answers to `../exercises/exercises.py`.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

# %% [markdown]
# ## appA.e1: parameters of a linear layer
#
# The weight grid has n_out rows and n_in columns. There is one bias per output. For 5 inputs and
# 3 outputs: 15 + 3 = 18.

# %%
def linear_params(n_in, n_out):
    """Number of parameters in nn.Linear(n_in, n_out), worked out by hand."""
    return n_in * n_out + n_out

# %% [markdown]
# ## appA.e2: learn a straight line
#
# One linear layer is exactly y = w·x + b. Plain gradient descent on the squared error finds w = 3
# and b = −1.

# %%
def learn_line(steps=500):
    """Train nn.Linear(1, 1) on y = 3x - 1; return (weight, bias)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    x = torch.linspace(-2, 2, 50).unsqueeze(1)
    y = 3 * x - 1
    layer = nn.Linear(1, 1)
    opt = torch.optim.SGD(layer.parameters(), lr=0.1)
    for _ in range(steps):
        loss = ((layer(x) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return layer.weight.item(), layer.bias.item()

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(linear_params, learn_line)
