# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 10: Multi-GPU and distributed training
#
# **In one sentence:** you will split training across several processes in six different ways,
# and check that each one computes exactly what a single process would.
#
# **Everyday analogy:** moving house with friends. You can each carry whole boxes (copy the work),
# share one heavy sofa (split a layer), or form a chain down the stairs (split the model in stages).

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[One model, one GPU] --> B[Data parallel: copies, average gradients]
#     A --> C[Fully sharded: split weights, gather when needed]
#     A --> D[Tensor parallel: split each layer]
#     A --> E[Pipeline parallel: split the layers in stages]
#     A --> F[Context parallel: split the sequence]
#     A --> G[Expert parallel: split the experts]
#     classDef base fill:#fff3bf,stroke:#f9a825
#     classDef way fill:#dbe9ff,stroke:#1565c0
#     class A base
#     class B,C,D,E,F,G way
# ```
#
# When a model or its data outgrows one GPU, we split the work. Every way of splitting answers one
# question: what does each GPU hold, and what must they tell each other? The answers use a handful
# of **collectives**, operations that every process joins. All of this runs on a laptop: several
# CPU processes talk through PyTorch's `gloo` backend exactly as GPUs talk through `nccl`.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | use the four collectives, build data parallelism and fully sharded training, and write tensor, pipeline, context and expert parallelism from scratch |
# | **You need** | Chapter 05 (the training loop), Chapter 06 (attention and experts) and Chapter 08 (training hooks) |
# | **Reading time** | about 90 minutes |
# | **Compute** | about 2 minutes on a laptop CPU, as 2 to 4 simulated processes. Full run: 2 GPUs, about 1 hour. |
# | **Tracks** | required for the scale-up track; optional elsewhere |

# %% [markdown]
# ## Setup
#
# Every demo here starts several processes. A process can only run functions it can import, so the
# demos live in the library modules this chapter builds; the notebook calls them through
# `simulate`.

# %%
import os
import time

import torch

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
WORLDS = (2,) if SMOKE else (2, 4)  # rank counts to try; quick runs start fewer processes
print(f"PyTorch {torch.__version__}; gloo available: {torch.distributed.is_gloo_available()}")

# %% [markdown]
# ## 1. Processes and collectives
#
# Distributed training runs one process per GPU. Each has a **rank** (0, 1, …) and knows the
# **world size**. They join a **process group** and then call collectives together:
#
# | Collective | Before (2 ranks) | After |
# |---|---|---|
# | all-reduce (sum) | [1, 2] and [3, 4] | both [4, 6] |
# | all-gather | [1, 2] and [3, 4] | both [1, 2, 3, 4] |
# | reduce-scatter | [1, 2, 3, 4] and [5, 6, 7, 8] | [6, 8] and [10, 12] |
# | all-to-all | [a0, a1] and [b0, b1] | [a0, b0] and [a1, b1] |
#
# Every collective must be called by every rank, in the same order, or the program waits forever.
# `simulate` starts the processes on the CPU with the `gloo` backend; `torchrun` does the same on
# GPUs with `nccl`, and the code inside does not change. Simulated ranks share one machine, so they
# meet through a small file (a `FileStore`) instead of a network address. This becomes
# `omni/train/distributed/launch.py`.

# %% tags=["export=omni/train/distributed/launch.py"]
import contextlib
import dataclasses
import os
import queue
import shutil
import sys
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from omni.core.errors import ConfigError


def _entry(rank, world, store_path, fn, args, results):
    """Join the process group, run fn, and report its result."""
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
    torch.set_num_threads(1)  # several processes share the CPU: one thread each, no thrashing
    if sys.platform != "win32":  # talk over loopback: a hostname lookup can stall for minutes
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    store = dist.FileStore(store_path, world)  # a network store waits on name lookups too
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world)
    try:
        results.put((rank, fn(rank, world, *args)))
    finally:
        dist.destroy_process_group()

# %% [markdown]
# Each new process imports the function it runs. A script such as this chapter's `main.py` would be
# imported too, and run again from the top, so `simulate` hides it while the processes start.

# %% tags=["export=omni/train/distributed/launch.py"]


@contextlib.contextmanager
def main_script_hidden():
    """Hide the running script from multiprocessing, so new processes do not run it again."""
    main = sys.modules["__main__"]
    path = main.__dict__.pop("__file__", None)
    try:
        yield
    finally:
        if path is not None:
            main.__file__ = path


def simulate(fn, world_size=2, *args, timeout=300):
    """Run fn(rank, world_size, *args) in CPU processes joined by gloo; results by rank."""
    ctx, folder = mp.get_context("spawn"), tempfile.mkdtemp(prefix="omni-simulate-")
    results, store = ctx.Queue(), os.path.join(folder, "store")
    procs = [ctx.Process(target=_entry, args=(r, world_size, store, fn, args, results))
             for r in range(world_size)]
    with main_script_hidden():  # a script such as this chapter's main.py has no main guard
        for p in procs:
            p.start()
    out, deadline = {}, time.monotonic() + timeout
    try:
        while len(out) < world_size:
            try:
                rank, value = results.get(timeout=1.0)
                out[rank] = value
            except queue.Empty:  # stop at once if a rank crashed, instead of waiting out timeout
                if any(p.exitcode not in (None, 0) for p in procs) or time.monotonic() > deadline:
                    codes = [p.exitcode for p in procs]
                    for p in procs:
                        p.kill()
                    raise RuntimeError(f"a process failed or hung: exit codes {codes}") from None
    finally:
        for p in procs:
            p.join(timeout=60)
        shutil.rmtree(folder, ignore_errors=True)
    return [out[r] for r in range(world_size)]

# %% [markdown]
# Here are the four collectives from the table, run by each rank.

# %% tags=["export=omni/train/distributed/launch.py"]


def collectives_demo(rank, world):
    """What each rank holds after each collective, starting from rank-dependent tensors."""
    x = torch.tensor([1.0, 2.0]) + 2 * rank
    reduced = x.clone()
    dist.all_reduce(reduced)
    gathered = torch.empty(2 * world)
    dist.all_gather_into_tensor(gathered, x)
    scattered = torch.empty(2)
    dist.reduce_scatter_tensor(scattered, torch.arange(1.0, 2 * world + 1) + 4 * rank)
    swapped = torch.empty(world)
    dist.all_to_all_single(swapped, torch.arange(world, dtype=torch.float) + 10 * rank)
    return {"all-reduce": reduced.tolist(), "all-gather": gathered.tolist(),
            "reduce-scatter": scattered.tolist(), "all-to-all": swapped.tolist()}

# %% [markdown]
# Run them on 2 simulated ranks.

# %%
from omni.train.distributed.launch import collectives_demo, simulate

for rank, held in enumerate(simulate(collectives_demo, 2)):
    print(f"rank {rank}: {held}")

# %% [markdown]
# ## 2. Data parallel: copies that average their gradients
#
# The simplest split: every rank holds the whole model and gets a different slice of the batch.
# After the backward pass, each rank's gradient covers only its slice, so the ranks **all-reduce**
# their gradients and divide by the world size. Now every rank holds the gradient of the whole
# batch, takes the same optimizer step, and the copies stay identical.
#
# Two details. The copies must start identical, so rank 0 **broadcasts** its weights. And the
# all-reduce runs as soon as each gradient is ready, from a hook, so communication overlaps with
# the rest of the backward pass. PyTorch's `DistributedDataParallel` adds gradient buckets on top;
# ours changes the model in place, so parameter names and checkpoints stay exactly as before. This
# becomes `omni/train/distributed/ddp.py`.

# %% tags=["export=omni/train/distributed/ddp.py"]
import torch
import torch.distributed as dist
import torch.nn as nn


def broadcast_parameters(model, src=0):
    """Make every rank's weights equal to rank src's."""
    for p in model.parameters():
        dist.broadcast(p.data, src)


def data_parallel(model):
    """Broadcast the weights, then average each gradient across ranks as soon as it is ready."""
    broadcast_parameters(model)
    world = dist.get_world_size()

    def average(p):
        """All-reduce one parameter's gradient and divide by the world size."""
        dist.all_reduce(p.grad)
        p.grad.div_(world)

    for p in model.parameters():
        if p.requires_grad:
            p.register_post_accumulate_grad_hook(average)
    return model

# %% [markdown]
# The check: two ranks, each with half of a batch, must end with the gradient that one process
# gets from the whole batch.

# %% tags=["export=omni/train/distributed/ddp.py"]


def tiny_model(seed=0):
    """A small two-layer network, the same on every rank for a given seed."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 1))


def ddp_matches_single(rank, world):
    """True if data-parallel gradients equal single-process gradients on the full batch."""
    torch.manual_seed(1)
    x, y = torch.randn(8 * world, 6), torch.randn(8 * world, 1)
    single = tiny_model(seed=0)
    nn.functional.mse_loss(single(x), y).backward()
    model = data_parallel(tiny_model(seed=rank))  # different seeds: the broadcast fixes them
    mine = slice(8 * rank, 8 * (rank + 1))
    nn.functional.mse_loss(model(x[mine]), y[mine]).backward()
    return all(torch.allclose(a.grad, b.grad, atol=1e-6)
               for a, b in zip(model.parameters(), single.parameters(), strict=True))

# %% [markdown]
# Run the check on 2 and 4 ranks.

# %%
from omni.train.distributed.ddp import ddp_matches_single

for world in WORLDS:
    print(f"{world} ranks: data-parallel gradients equal one process's:",
          all(simulate(ddp_matches_single, world)))

# %% [markdown]
# ## 3. Fully sharded data parallel: split the weights too
#
# Data parallelism keeps a full copy of the weights, gradients and optimizer state on every GPU.
# With AdamW in fp32 that is 16 bytes per parameter: a 1-billion-parameter model needs 16 GB on
# each GPU before any activations. **Fully sharded data parallel (FSDP)** keeps only 1/world of
# each on each rank:
#
# 1. Before a block runs, the ranks **all-gather** its weights, use them, and free them again.
# 2. After the backward pass of a block, they **reduce-scatter** its gradients: each rank keeps the
#    averaged gradient of its own shard only.
# 3. Each rank's optimizer updates its own shard.
#
# PyTorch's FSDP2 does this with `fully_shard`, applied to each block and then to the whole model.
# The weights become distributed tensors (`DTensor`), each holding one shard. Saving needs the full
# tensors back, so two small hooks gather them when a state dict is made. With
# them, Chapter 05's unchanged loop saves the usual checkpoint. This becomes
# `omni/train/distributed/fsdp.py`.

# %% tags=["export=omni/train/distributed/fsdp.py"]
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from omni.train.distributed.ddp import broadcast_parameters


def device_mesh(world):
    """A one-dimensional mesh of all ranks: on GPUs with nccl, on the CPU with gloo.

    Ask the backend, not torch.cuda: simulated ranks (gloo) on a machine with a GPU still hold CPU
    tensors, and a GPU mesh over them crashes.
    """
    from torch.distributed.device_mesh import init_device_mesh
    return init_device_mesh("cuda" if dist.get_backend() == "nccl" else "cpu", (world,))


def fully_sharded(model, mesh=None):
    """Shard each block, then the rest of the model, across all ranks (FSDP2)."""
    from torch.distributed.fsdp import fully_shard
    broadcast_parameters(model)  # every rank shards the same starting weights
    mesh = mesh or device_mesh(dist.get_world_size())
    for block in getattr(model, "blocks", []):
        fully_shard(block, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model

# %% [markdown]
# A state dict of a sharded model holds `DTensor` shards. The hooks below swap each one for the full
# tensor, gathered from all ranks. Gathering is a collective, so every rank must save, and a tied
# weight (Chapter 06 shares the embedding with the output layer) must be gathered once, so both
# names keep pointing at one tensor.

# %% tags=["export=omni/train/distributed/fsdp.py"]


def full(t):
    """The whole tensor behind a DTensor shard (a collective), or t itself."""
    return t.full_tensor() if isinstance(t, DTensor) else t


def gather_on_save(model):
    """Make model.state_dict() return full tensors; tied weights stay shared."""

    def hook(module, state_dict, prefix, local_metadata):
        """Replace shards with full tensors, in place."""
        gathered = {}
        for name, value in list(state_dict.items()):
            key = (value.to_local() if isinstance(value, DTensor) else value).data_ptr()
            if key not in gathered:
                gathered[key] = full(value).detach().cpu()
            state_dict[name] = gathered[key]

    model.register_state_dict_post_hook(hook)
    return model


def gather_optimizer_on_save(optimizer):
    """Make optimizer.state_dict() return full tensors (such as AdamW's moments)."""

    def hook(opt, state_dict):
        """Replace sharded optimizer state with full tensors."""
        for per_param in state_dict["state"].values():
            for name, value in list(per_param.items()):
                if torch.is_tensor(value):
                    per_param[name] = full(value).cpu()
        return state_dict

    optimizer.register_state_dict_post_hook(hook)
    return optimizer

# %% [markdown]
# The check: shard Chapter 06's model, train a step, save it with Chapter 05's `save_checkpoint`,
# load it into a plain model, and compare. It also reports how much of the model each rank holds.

# %% tags=["export=omni/train/distributed/fsdp.py"]


def fsdp_round_trip(rank, world, folder):
    """(saved weights equal the sharded model's, share of the weights this rank holds)."""
    from omni.core.checkpoint import load_checkpoint, save_checkpoint
    from omni.nn.modern.model import ModernConfig, ModernGPT

    config = ModernConfig(vocab_size=64, seq_len=16, d_model=32, n_layers=2, n_heads=4)
    torch.manual_seed(0)
    model = gather_on_save(fully_sharded(ModernGPT(config)))
    optimizer = gather_optimizer_on_save(torch.optim.AdamW(model.parameters(), lr=1e-3))
    ids = torch.randint(0, 64, (2, 8))
    model(ids, ids)[1].backward()
    optimizer.step()
    save_checkpoint(f"{folder}/rank{rank}", model, optimizer, step=1)  # every rank: a collective
    plain = ModernGPT(config)
    load_checkpoint(f"{folder}/rank{rank}", plain, restore_rng=False)
    now = model.state_dict()
    same = all(torch.equal(plain.state_dict()[k], v) for k, v in now.items())
    held = sum(p.to_local().numel() for p in model.parameters())
    return same, held / sum(p.numel() for p in model.parameters())

# %% [markdown]
# Run it on 2 and 4 ranks.

# %%
import tempfile

from omni.train.distributed.fsdp import fsdp_round_trip

for world in WORLDS:
    with tempfile.TemporaryDirectory() as folder:
        results = simulate(fsdp_round_trip, world, folder)
    print(f"{world} ranks: checkpoint round trip exact: {all(r[0] for r in results)}; "
          f"each rank holds {results[0][1]:.0%} of the weights")

# %% [markdown]
# ## 4. Tensor parallel: split each layer
#
# FSDP still runs every layer whole on each GPU. **Tensor parallelism (TP)** splits the layers
# themselves. The Megatron recipe for a feed-forward block:
#
# 1. The first linear layer is **column parallel**: each rank holds some of its output columns and
#    computes those outputs from the full input. No communication.
# 2. The activation runs on each rank's own columns.
# 3. The second linear layer is **row parallel**: each rank holds the matching input rows, computes
#    a partial result, and an **all-reduce** sums the partial results.
#
# One all-reduce per block, forward and backward. The backward pass needs the mirror image: the
# input of the column-parallel layer gets its gradient summed across ranks. Two tiny autograd
# functions express this pairing: `copy_to_ranks` is the identity going forward and an all-reduce
# going back; `sum_across_ranks` is the reverse. This becomes `omni/train/distributed/tp.py`.

# %% tags=["export=omni/train/distributed/tp.py"]
import torch
import torch.distributed as dist
import torch.nn as nn


class CopyToRanks(torch.autograd.Function):
    """Forward: identity. Backward: sum the gradient across ranks."""

    @staticmethod
    def forward(ctx, x):
        """Every rank already has x."""
        return x

    @staticmethod
    def backward(ctx, grad):
        """Each rank's columns contributed to x's gradient: add them up."""
        grad = grad.clone()
        dist.all_reduce(grad)
        return grad


class SumAcrossRanks(torch.autograd.Function):
    """Forward: sum the partial results across ranks. Backward: identity."""

    @staticmethod
    def forward(ctx, x):
        """Add up every rank's partial result."""
        x = x.clone()
        dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        """Every rank needs the whole gradient of the sum."""
        return grad

# %% [markdown]
# The two layers take their slice of an existing `nn.Linear`, so we can compare with the dense
# version directly.

# %% tags=["export=omni/train/distributed/tp.py"]


class ColumnParallelLinear(nn.Module):
    """This rank's share of a linear layer's outputs."""

    def __init__(self, dense, rank, world):
        super().__init__()
        rows = dense.out_features // world
        self.weight = nn.Parameter(dense.weight.detach()[rank * rows:(rank + 1) * rows].clone())

    def forward(self, x):
        """Full input -> this rank's output columns."""
        return CopyToRanks.apply(x) @ self.weight.T


class RowParallelLinear(nn.Module):
    """This rank's share of a linear layer's inputs; the partial results are summed."""

    def __init__(self, dense, rank, world):
        super().__init__()
        cols = dense.in_features // world
        self.weight = nn.Parameter(dense.weight.detach()[:, rank * cols:(rank + 1) * cols].clone())

    def forward(self, x_part):
        """This rank's input columns -> the full output, summed across ranks."""
        return SumAcrossRanks.apply(x_part @ self.weight.T)

# %% [markdown]
# The check compares the outputs and every gradient with the dense block: each rank's weight
# gradients must equal its slice of the dense ones.

# %% tags=["export=omni/train/distributed/tp.py"]


def tp_matches_dense(rank, world):
    """True if a tensor-parallel feed-forward block matches the dense one, outputs and gradients."""
    torch.manual_seed(0)
    up, down = nn.Linear(8, 16, bias=False), nn.Linear(16, 8, bias=False)
    x = torch.randn(4, 8, requires_grad=True)
    dense = down(nn.functional.gelu(up(x)))
    dense.square().sum().backward()
    col, row = ColumnParallelLinear(up, rank, world), RowParallelLinear(down, rank, world)
    xt = x.detach().clone().requires_grad_(True)
    out = row(nn.functional.gelu(col(xt)))
    out.square().sum().backward()
    rows = 16 // world
    mine = slice(rank * rows, (rank + 1) * rows)
    return (torch.allclose(out, dense, atol=1e-5) and torch.allclose(xt.grad, x.grad, atol=1e-5)
            and torch.allclose(col.weight.grad, up.weight.grad[mine], atol=1e-5)
            and torch.allclose(row.weight.grad, down.weight.grad[:, mine], atol=1e-5))

# %% [markdown]
# Check it on 2 and 4 ranks.

# %%
from omni.train.distributed.tp import tp_matches_dense

for world in WORLDS:
    print(f"{world} ranks: tensor parallel equals dense (outputs and gradients):",
          all(simulate(tp_matches_dense, world)))

# %% [markdown]
# ## 5. Pipeline parallel: split the layers in stages
#
# **Pipeline parallelism (PP)** gives each rank a run of consecutive layers: rank 0 the first half,
# rank 1 the second. Activations flow forward from rank to rank, gradients flow back. Fed one batch
# at a time, all but one rank would wait, so the batch is cut into **micro-batches** that follow
# each other down the pipe.
#
# The **one forward, one backward (1F1B)** schedule keeps memory low. After a short warm-up, each
# stage alternates a forward of a new micro-batch with a backward of an old one. So it never holds
# more than a few micro-batches' activations. The idle time at the start and end, the **bubble**, is
# about (stages − 1) / micro-batches of the total. Sends must not block, or two stages wait for each
# other forever. This becomes `omni/train/distributed/pp.py`.

# %% tags=["export=omni/train/distributed/pp.py"]
import torch
import torch.distributed as dist
import torch.nn as nn


def one_f_one_b(stage, stages, micro):
    """The 1F1B order for one stage: [("F", 0), ("F", 1), ("B", 0), ...]."""
    warm = min(stages - stage - 1, micro)
    order, forward, backward = [("F", i) for i in range(warm)], warm, 0
    while backward < micro:
        if forward < micro:
            order.append(("F", forward))
            forward += 1
        order.append(("B", backward))
        backward += 1
    return order

# %% [markdown]
# `run_pipeline` follows that order. It receives each input from the stage before, sends each
# output to the stage after, and on the way back does the same with gradients. The last stage
# computes the loss and returns its sum.

# %% tags=["export=omni/train/distributed/pp.py"]


def run_pipeline(stage_model, stage, stages, inputs, targets, loss_fn, shape):
    """Forward and backward of every micro-batch through this stage; the loss on the last stage."""
    sends, saved, outputs, total = [], {}, {}, None
    for kind, i in one_f_one_b(stage, stages, len(inputs)):
        if kind == "F":
            x = inputs[i] if stage == 0 else torch.empty(shape)
            if stage > 0:
                dist.recv(x, stage - 1)
                x.requires_grad_(True)
            saved[i], y = x, stage_model(x)
            if stage == stages - 1:
                outputs[i] = loss_fn(y, targets[i]) / len(inputs)
                total = outputs[i].detach() + (0 if total is None else total)
            else:
                outputs[i] = y
                sends.append(dist.isend(y.detach(), stage + 1))
        else:
            if stage == stages - 1:
                outputs[i].backward()
            else:
                grad = torch.empty(shape)
                dist.recv(grad, stage + 1)
                outputs[i].backward(grad)
            if stage > 0:
                sends.append(dist.isend(saved[i].grad, stage - 1))
    for request in sends:
        request.wait()
    return total

# %% [markdown]
# The check: a 5-layer network cut into two stages, 4 micro-batches, against the same network run
# whole in one process. The pipeline's loss and gradients must match.

# %% tags=["export=omni/train/distributed/pp.py"]


def pp_matches_sequential(rank, world):
    """True if the pipelined loss and this stage's gradients match one process (world = 2)."""
    torch.manual_seed(0)
    layers = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 1))
    x, y = torch.randn(8, 4), torch.randn(8, 1)
    whole = [p.detach().clone() for p in layers.parameters()]
    loss = nn.functional.mse_loss(layers(x), y)
    loss.backward()
    reference = [p.grad.clone() for p in layers.parameters()]
    for p, w in zip(layers.parameters(), whole, strict=True):
        p.grad, p.data = None, w
    stage_model = layers[:2] if rank == 0 else layers[2:]
    total = run_pipeline(stage_model, rank, world, list(x.chunk(4)), list(y.chunk(4)),
                         nn.functional.mse_loss, (2, 8))
    mine = reference[:2] if rank == 0 else reference[2:]
    grads_ok = all(torch.allclose(p.grad, g, atol=1e-6)
                   for p, g in zip(stage_model.parameters(), mine, strict=True))
    return grads_ok and (rank == 0 or torch.allclose(total, loss.detach(), atol=1e-6))

# %% [markdown]
# Two stages, and the order each one follows.

# %%
from omni.train.distributed.pp import one_f_one_b, pp_matches_sequential

for stage in (0, 1):
    print(f"stage {stage}:", " ".join(f"{k}{i}" for k, i in one_f_one_b(stage, 2, 4)))
print("pipeline equals one process (loss and gradients):", all(simulate(pp_matches_sequential, 2)))

# %% [markdown]
# ## 6. Context parallel: split the sequence
#
# Attention over a very long sequence needs memory for every pair of positions. **Context
# parallelism (CP)** gives each rank a chunk of the sequence. Queries stay put; the keys and values
# travel around a *ring*: at each step every rank passes the chunk it holds to its neighbor. After
# world steps, every query chunk has met every key chunk.
#
# Each rank combines the partial attention results with the **online softmax** trick from
# FlashAttention: it keeps a running log-sum-exp of the scores, and rescales the running output
# whenever a new chunk raises it. With a causal mask, a chunk skips keys that come after it, and
# masks within its own chunk. This becomes `omni/train/distributed/cp.py`.

# %% tags=["export=omni/train/distributed/cp.py"]
import torch
import torch.distributed as dist


def merge(out, lse, scores, values):
    """Fold one block of attention scores into a running (output, log-sum-exp) pair."""
    block_lse = torch.logsumexp(scores, dim=-1)
    new_lse = torch.logaddexp(lse, block_lse)
    block = torch.softmax(scores, dim=-1) @ values
    keep, add = torch.exp(lse - new_lse)[..., None], torch.exp(block_lse - new_lse)[..., None]
    return out * keep + block * add, new_lse


def ring_attention(q, k, v, rank, world):
    """Causal attention of this rank's chunk (B, H, T, D) over the whole sequence, via a ring."""
    out, lse = torch.zeros_like(q), torch.full(q.shape[:-1], -float("inf"))
    kv, scale = torch.stack([k, v]), q.shape[-1] ** -0.5
    for step in range(world):
        source = (rank - step) % world  # the rank whose chunk we hold now
        if source <= rank:  # later chunks are in the future: causal attention skips them
            scores = (q @ kv[0].transpose(-1, -2)) * scale
            if source == rank:
                own = torch.ones(q.shape[2], q.shape[2], dtype=torch.bool).tril()
                scores = scores.masked_fill(~own, -float("inf"))
            out, lse = merge(out, lse, scores, kv[1])
        if step < world - 1:  # pass the chunk on to the next rank
            incoming = torch.empty_like(kv)
            requests = [dist.isend(kv.contiguous(), (rank + 1) % world),
                        dist.irecv(incoming, (rank - 1) % world)]
            for request in requests:
                request.wait()
            kv = incoming
    return out

# %% [markdown]
# The check: random queries, keys and values for the whole sequence; each rank takes its chunk.

# %% tags=["export=omni/train/distributed/cp.py"]


def cp_matches_full(rank, world):
    """True if ring attention on this rank's chunk equals full causal attention there."""
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, 2, 4 * world, 8) for _ in range(3))
    full = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    mine = slice(4 * rank, 4 * (rank + 1))
    return torch.allclose(ring_attention(q[:, :, mine], k[:, :, mine], v[:, :, mine], rank, world),
                          full[:, :, mine], atol=1e-5)

# %% [markdown]
# Check it on 2 and 4 ranks.

# %%
from omni.train.distributed.cp import cp_matches_full

for world in WORLDS:
    print(f"{world} ranks: ring attention equals full attention:", all(simulate(cp_matches_full,
                                                                              world)))

# %% [markdown]
# ## 7. Expert parallel: split the experts
#
# Chapter 06's mixture of experts sends each token to its top experts. With **expert parallelism
# (EP)**, each rank holds only some of the experts; the router stays copied on every rank. A forward
# pass becomes:
#
# 1. Route the local tokens, and sort the (token, expert) pairs by the rank that owns the expert.
# 2. **All-to-all**: send each rank the tokens for its experts. First the counts, then the tokens.
# 3. Each rank runs its own experts on what it received.
# 4. All-to-all back, and add each result into its token with the router's weight.
#
# The check shards a real Chapter 06 `MoE` layer and compares with running it whole. This becomes
# `omni/train/distributed/ep.py`.

# %% tags=["export=omni/train/distributed/ep.py"]
import torch
import torch.distributed as dist

from omni.nn.modern.moe import MoE


def exchange(tensor, send_counts, recv_counts):
    """All-to-all with uneven splits along the first dimension."""
    out = tensor.new_empty((sum(recv_counts), *tensor.shape[1:]))
    dist.all_to_all_single(out, tensor.contiguous(), recv_counts, send_counts)
    return out


@torch.no_grad()
def expert_parallel(moe, x, rank, world):
    """Chapter 06's MoE forward pass with experts split across ranks (each runs only its own)."""
    flat = x.reshape(-1, x.shape[-1])
    weights, experts, _ = moe.route(flat)
    per_rank = moe.n_experts // world
    token = torch.arange(len(flat)).repeat_interleave(moe.top_k)
    expert, weight = experts.flatten(), weights.flatten()
    order = torch.argsort(expert // per_rank, stable=True)  # group the pairs by owning rank
    token, expert, weight = token[order], expert[order], weight[order]
    send = torch.bincount(expert // per_rank, minlength=world)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    send, recv = send.tolist(), recv.tolist()
    arrived, ids = exchange(flat[token], send, recv), exchange(expert, send, recv)
    done = torch.zeros_like(arrived)
    for e in range(rank * per_rank, (rank + 1) * per_rank):  # this rank's experts only
        mine = ids == e
        if mine.any():
            done[mine] = moe.experts[e](arrived[mine])
    back = exchange(done, recv, send)
    out = torch.zeros_like(flat)
    out.index_add_(0, token, back * weight[:, None])
    return out.view_as(x)

# %% [markdown]
# The check gives every rank different tokens and the same layer.

# %% tags=["export=omni/train/distributed/ep.py"]


def ep_matches_local(rank, world):
    """True if the expert-parallel forward pass equals the whole MoE layer on this rank's tokens."""
    torch.manual_seed(0)
    moe = MoE(d_model=8, hidden=16, n_experts=2 * world, top_k=2)
    torch.manual_seed(10 + rank)  # every rank has different tokens
    x = torch.randn(2, 5, 8)
    with torch.no_grad():
        whole = moe(x)[0]
    return torch.allclose(expert_parallel(moe, x, rank, world), whole, atol=1e-5)

# %% [markdown]
# Check it on 2 and 4 ranks.

# %%
from omni.train.distributed.ep import ep_matches_local

for world in WORLDS:
    print(f"{world} ranks: expert parallel equals the whole layer:",
          all(simulate(ep_matches_local, world)))

# %% [markdown]
# ## 8. Training with the loop you already have
#
# Chapter 05's loop has a `wrap_model` hook, and Chapter 08 builds the hooks from the config.
# `distributed_hooks` swaps in a wrapper for `parallel.strategy`:
#
# - `single`: unchanged;
# - `ddp`: broadcast the weights and average gradients (section 2);
# - `fsdp`: shard the model, and gather full tensors when checkpoints are saved (section 3).
#
# The loop itself does not change. Each rank seeds its data differently, so the ranks see different
# batches, and saves to its own run folder (rank 0 to the usual one). This finishes
# `omni/train/distributed/launch.py`.

# %% tags=["export=omni/train/distributed/launch.py"]


def distributed_hooks(config, base):
    """base, with wrap_model (and build_optimizer) set for parallel.strategy."""
    strategy = config.parallel.strategy
    if strategy == "single":
        return base
    from omni.train.distributed.ddp import data_parallel
    from omni.train.distributed.fsdp import fully_sharded, gather_on_save, gather_optimizer_on_save
    if strategy == "ddp":
        return dataclasses.replace(base, wrap_model=lambda m: data_parallel(base.wrap_model(m)))
    if strategy == "fsdp":
        return dataclasses.replace(
            base, wrap_model=lambda m: gather_on_save(fully_sharded(base.wrap_model(m))),
            build_optimizer=lambda m, c: gather_optimizer_on_save(base.build_optimizer(m, c)))
    raise ConfigError(f"parallel.strategy = {strategy!r} is not available in the training loop; "
                      "use single, ddp or fsdp (expert parallelism: see Chapter 10, bonus 02)")

# %% [markdown]
# Before trusting it, check it: Chapter 05's loop, wrapped by `distributed_hooks`, must train
# exactly like one process that sees the whole batch.

# %% tags=["export=omni/train/distributed/launch.py"]


class HalfBatch:
    """Data for the check: this rank's slice of one fixed batch (all of it when world is 1)."""

    def __init__(self, rank, world):
        torch.manual_seed(5)
        self.x, self.y = torch.randn(8, 6), torch.randn(8, 1)
        self.mine = slice(8 // world * rank, 8 // world * (rank + 1))

    def get_batch(self, split, batch_size, seq_len, device="cpu"):
        """The same slice every time."""
        return self.x[self.mine], self.y[self.mine]


class Regression(torch.nn.Module):
    """A tiny model with the loop's interface: model(x, y) -> (prediction, loss)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(),
                                       torch.nn.Linear(16, 1))

    def forward(self, x, y):
        """Mean squared error of the prediction."""
        out = self.net(x)
        return out, torch.nn.functional.mse_loss(out, y)

# %% [markdown]
# Train the same model 5 steps on the whole batch, and 5 steps wrapped on each rank's half.

# %% tags=["export=omni/train/distributed/launch.py"]


def loop_matches_single(rank, world, strategy):
    """True if 5 steps of Chapter 05's loop with distributed_hooks equal one process's 5 steps."""
    from omni.core.config import Config
    from omni.train.loop import TrainHooks, train

    cfg = Config()
    cfg.train.max_steps, cfg.train.batch_size, cfg.eval.every_steps, cfg.eval.iters = 5, 8, 5, 1
    cfg.optim.warmup_steps, cfg.optim.schedule, cfg.optim.lr = 0, "constant", 0.01
    single = Regression()
    expected = train(single, HalfBatch(0, 1), cfg, device="cpu")["losses"]  # gloo: CPU tensors
    cfg.parallel.strategy = strategy
    model = Regression()
    hooks = distributed_hooks(cfg, TrainHooks())
    mine = train(model, HalfBatch(rank, world), cfg, hooks, device="cpu")["losses"]
    mine = torch.tensor(mine)
    dist.all_reduce(mine)  # each rank's loss covers half the batch: average them
    return torch.allclose(mine / world, torch.tensor(expected), atol=1e-5)

# %% [markdown]
# Run it for both strategies on 2 ranks.

# %%
from omni.train.distributed.launch import loop_matches_single

for strategy in ("ddp", "fsdp"):
    print(f"{strategy}: Chapter 05's loop on 2 ranks trains like one process:",
          all(simulate(loop_matches_single, 2, strategy)))

# %% [markdown]
# `run_rank` trains a config's stage as one rank. It is what both `simulate` and `torchrun` start.

# %% tags=["export=omni/train/distributed/launch.py"]


def run_rank(rank, world, config_path, overrides=()):
    """Train config_path's stage as one rank of world; returns this rank's final loss."""
    from omni.core.config import load_config
    from omni.train import stages
    from omni.train.hooks import hooks_from_config

    cfg = load_config(config_path, list(overrides))
    cfg.run.seed += rank  # different batches on each rank; the weights start equal anyway
    if rank:
        cfg.run.name = f"{cfg.run.name}-rank{rank}"
    on_gpu = dist.get_backend() == "nccl"  # gloo (--simulate, or no GPU) joins CPU processes
    device = f"cuda:{rank % torch.cuda.device_count()}" if on_gpu else "cpu"
    if on_gpu:  # FSDP's device mesh uses the current GPU: without this, every rank shares GPU 0
        torch.cuda.set_device(device)
    hooks = distributed_hooks(cfg, hooks_from_config(cfg, device))
    summary = stages.load_stage(cfg.train.stage).run(cfg, hooks=hooks, device=device)
    return summary["final_loss"]

# %% [markdown]
# `omni train` starts the ranks for you:
#
# ```bash
# # on a laptop: 2 CPU processes joined by gloo
# omni train pretrain --config chapters/ch10_distributed/configs/smoke.toml --simulate 2
# # on a machine with 2 GPUs: torchrun starts one process per GPU, joined by nccl
# torchrun --nproc-per-node 2 -m omni.cli.main train pretrain \
#     --config chapters/ch10_distributed/configs/fsdp.toml
# ```
#
# Here is the same smoke run from the notebook: Chapter 06's model trained with data parallelism
# on 2 simulated ranks, then with fully sharded data parallelism.

# %%
from omni.train.distributed.launch import run_rank

steps = ["train.max_steps=6", "eval.every_steps=6"] if SMOKE else []
for strategy in ("ddp", "fsdp"):
    start = time.perf_counter()
    losses = simulate(run_rank, 2, "configs/smoke.toml",
                      ["run.out_dir=../../runs", f"parallel.strategy={strategy}",
                       f"run.name=ch10-{strategy}", *steps])
    print(f"{strategy}: final loss by rank {[round(x, 3) for x in losses]} "
          f"({time.perf_counter() - start:.0f} s)")

# %% [markdown]
# Each rank reports the loss of its own batch, so the two numbers differ a little; the weights are
# the same on both ranks after every step. FSDP prints exactly the same losses as data parallelism:
# sharding changes where the numbers live, not what is computed.

# %% [markdown]
# ## 9. Choosing a strategy
#
# | Your problem | Start with | Communication per step |
# |---|---|---|
# | The model fits on one GPU; you want more speed | data parallel | one all-reduce of the gradients |
# | The weights, gradients and optimizer state do not fit | fully sharded (FSDP) | all-gather weights, reduce-scatter gradients |
# | One layer's matrices are too big, or FSDP is slow between machines | tensor parallel, within one machine | an all-reduce in every block |
# | Very deep models across many machines | pipeline parallel | point-to-point, plus the bubble |
# | Sequences of 100,000+ tokens | context parallel | key-value chunks around a ring |
# | Many experts | expert parallel | two all-to-alls per expert layer |
#
# Large runs combine them on a **device mesh**. Tensor parallelism stays inside a machine, where
# links are fastest; FSDP spans machines; pipeline stages come in when even that is not enough.
# torchtitan and Megatron are the reference implementations (bonus 02). Measure **scaling efficiency**:
# throughput on N GPUs divided by N times the throughput on one. Above 90% is good for data
# parallelism within one machine.

# %% [markdown]
# The function below runs a distributed smoke training from a config on simulated ranks. It goes
# into `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Train a config's stage on N simulated CPU ranks; print each rank's final loss."""
    import argparse

    from omni.train.distributed.launch import run_rank, simulate

    parser = argparse.ArgumentParser(description="Chapter 10: distributed training")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--world-size", type=int, default=2, help="simulated processes")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    losses = simulate(run_rank, args.world_size, args.config, args.overrides, timeout=3600)
    print(f"final loss by rank: {[round(x, 3) for x in losses]}")

# %% [markdown]
# Run it here with 4 simulated ranks (2 in a quick run) and fully sharded data parallelism.

# %%
main(["--world-size", str(WORLDS[-1]), "run.out_dir=../../runs", "run.name=ch10-summary",
      "parallel.strategy=fsdp", f"train.max_steps={6 if SMOKE else 40}", "eval.every_steps=1000"])

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | The program hangs | One rank skipped a collective, or called them in another order | Every rank must run the same collectives; check branches on rank |
# | Ranks drift apart | Weights did not start equal, or a gradient was not averaged | Broadcast at start; check the gradients are equal across ranks |
# | Pipeline hangs at the first step | Two stages both wait to send | Use non-blocking sends (`isend`) |
# | Saving a sharded model fails or hangs | Shards saved as is, or only rank 0 gathered | Gather full tensors on every rank (a collective) |
# | Speed-up far below N | Communication not overlapped, or slow links | Overlap gradients with backward (bonus 01); keep tensor parallel inside one machine |
# | Out of memory with data parallel | Every rank holds everything | Switch to FSDP; add activation checkpointing (exercise 2) |

# %% [markdown]
# ## Scale-up path
#
# - **Real GPUs:** run `configs/ddp.toml` and `configs/fsdp.toml` with `torchrun` on 2 to 8 GPUs and
#   record the scaling efficiency in `expected/outputs.md` (`tests/test_multigpu.py` checks it).
# - **Many machines:** `torchrun --nnodes` with a rendezvous address; FSDP across machines,
#   tensor parallelism within.
# - **Production stacks:** torchtitan composes FSDP2, tensor, pipeline and context parallelism on a
#   device mesh; Megatron adds fused kernels and interleaved pipelines (bonus 02).

# %% [markdown]
# ## Recap
#
# - Ranks cooperate through four collectives; every rank must call them in the same order.
# - Data parallelism copies the model and averages gradients; FSDP also shards the weights.
# - Tensor parallelism splits each layer: column parallel, then row parallel, one all-reduce.
# - Pipelines split the layers; 1F1B keeps memory low; the bubble shrinks with more micro-batches.
# - Context parallelism passes key-value chunks around a ring; expert parallelism uses all-to-all.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** measure all-reduce bandwidth for different message sizes.
# 2. **Core:** combine FSDP with activation checkpointing, and measure the memory saved.
# 3. **Stretch:** two-dimensional parallelism: tensor parallel inside groups, data parallel across
#    them.
#
# ## Further reading
#
# - [Pretraining frameworks](../../docs/resources.md#4-pretraining-frameworks-scale-up): torchtitan,
#   Megatron, nanotron and picotron.
# - [Courses, books, playbooks](../../docs/resources.md#1-courses-books-playbooks): the Ultra-Scale
#   Playbook explains every strategy with measurements.
# - [Minimal codebases](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line):
#   picotron implements each parallelism in a few hundred lines.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
