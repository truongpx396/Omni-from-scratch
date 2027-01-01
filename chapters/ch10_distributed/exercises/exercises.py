# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 10 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: Chapter 06's model and PyTorch's saved-tensor hooks.

# %%
import torch

from omni.nn.modern.model import ModernConfig, ModernGPT

# %% [markdown]
# ## Exercise ch10.e1 (warm-up): all-reduce bandwidth
#
# Timing an all-reduce of a message gives its **algorithm bandwidth**: bytes divided by seconds. A
# ring all-reduce over n ranks sends each byte 2 × (n − 1) / n times, so the **bus bandwidth**, the
# speed of the links, is the algorithm bandwidth times that factor. Benchmark tools such as
# nccl-tests report both. Write the two formulas, in gigabytes per second.

# %%
def bandwidths(message_bytes, seconds, world):
    """(algorithm bandwidth, bus bandwidth) in GB/s for one all-reduce."""
    raise NotImplementedError("TODO: bytes / seconds, then times 2 (n - 1) / n")

# %% [markdown]
# ## Exercise ch10.e2 (core): activation checkpointing
#
# Fully sharded data parallel (FSDP) shards the weights, but activations stay whole on each rank. Activation checkpointing frees
# a block's activations after the forward pass and recomputes them during the backward pass.
# Chapter 06's model has a switch for it (`model.gradient_checkpointing`); it works the same under
# FSDP. Measure what it saves: count the bytes that autograd saves for the backward pass, with
# `torch.autograd.graph.saved_tensors_hooks`, during one forward pass.

# %%
def saved_bytes(model, ids, checkpointing):
    """(bytes autograd saves during model(ids, ids), the loss) with checkpointing on or off."""
    raise NotImplementedError("TODO: a pack hook that adds up t.numel() * t.element_size()")

# %% [markdown]
# ## Exercise ch10.e3 (stretch): a two-dimensional mesh
#
# Large runs combine tensor parallelism inside a machine with data parallelism across machines. On
# `world` ranks with tensor-parallel groups of size `tp`, consecutive ranks form a tensor-parallel
# group, and ranks at the same position in each group form a data-parallel group. Return both lists
# of groups. With 4 ranks and tp = 2: tensor groups [[0, 1], [2, 3]], data groups [[0, 2], [1, 3]].

# %%
def mesh_groups(world, tp):
    """(tensor-parallel groups, data-parallel groups) as lists of rank lists."""
    raise NotImplementedError("TODO: reshape range(world) into (world // tp, tp)")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def check_checkpointing(fn):
    """Checkpointing saves fewer bytes and gives the same loss."""
    torch.manual_seed(0)
    model = ModernGPT(ModernConfig(vocab_size=64, seq_len=32, d_model=32, n_layers=4, n_heads=4))
    model.train()
    ids = torch.randint(0, 64, (2, 32))
    plain, loss = fn(model, ids, False)
    light, loss2 = fn(model, ids, True)
    return light < 0.7 * plain and torch.allclose(loss, loss2)


def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    tests = {
        "e1": lambda: (e1(2e9, 1.0, 2) == (2.0, 2.0) and e1(1e9, 0.5, 4) == (2.0, 3.0)),
        "e2": lambda: check_checkpointing(e2),
        "e3": lambda: (e3(4, 2) == ([[0, 1], [2, 3]], [[0, 2], [1, 3]])
                       and e3(8, 4) == ([[0, 1, 2, 3], [4, 5, 6, 7]],
                                        [[0, 4], [1, 5], [2, 6], [3, 7]])),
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
    run_checks(bandwidths, saved_bytes, mesh_groups)
