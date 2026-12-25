# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 10 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

# %% [markdown]
# ## ch10.e1: bandwidth
#
# Bus bandwidth lets you compare runs with different numbers of ranks against the link's rated
# speed. With gloo on one laptop it is a few GB/s; NVLink between GPUs reaches hundreds.

# %%
def bandwidths(message_bytes, seconds, world):
    """(algorithm bandwidth, bus bandwidth) in GB/s for one all-reduce."""
    algorithm = message_bytes / seconds / 1e9
    return algorithm, algorithm * 2 * (world - 1) / world

# %% [markdown]
# ## ch10.e2: activation checkpointing
#
# With checkpointing, each block keeps only its input; the activations inside are recomputed in
# the backward pass, which costs about one more forward pass. The saving grows with the number of
# blocks and the sequence length. Under fully sharded data parallel, switch it on before calling
# `fully_sharded`.

# %%
def saved_bytes(model, ids, checkpointing):
    """(bytes autograd saves during model(ids, ids), the loss) with checkpointing on or off."""
    total = [0]

    def pack(t):
        """Count a tensor saved for the backward pass."""
        total[0] += t.numel() * t.element_size()
        return t

    model.gradient_checkpointing = checkpointing
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = model(ids, ids)[1]
    return total[0], loss.detach()

# %% [markdown]
# ## ch10.e3: a two-dimensional mesh
#
# Putting consecutive ranks in a tensor-parallel group keeps its frequent all-reduces on one
# machine's fast links; the data-parallel all-reduce, once per step, crosses machines. PyTorch's
# `init_device_mesh("cuda", (dp, tp))` builds exactly these groups.

# %%
def mesh_groups(world, tp):
    """(tensor-parallel groups, data-parallel groups) as lists of rank lists."""
    grid = torch.arange(world).reshape(world // tp, tp)
    return grid.tolist(), grid.T.tolist()

# %% [markdown]
# Run the checks on the three answers.

# %%
run_checks(bandwidths, saved_bytes, mesh_groups)
