# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 08 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the data, the model shape and the checks from the exercises file.

# %%
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import CONFIG, TINY, data, run_checks  # noqa: E402

from omni.bench.harness import bench_config, time_steps  # noqa: E402
from omni.core.config import load_config  # noqa: E402
from omni.nn.gpt import GPT  # noqa: E402

# %% [markdown]
# ## ch08.e1: speed against batch size
#
# Every step pays a fixed cost: launching operations, Python overhead, the optimizer update. A
# bigger batch spreads that cost over more tokens, so tokens per second rise. The rise flattens
# once the hardware is busy. On a GPU, it stops when memory runs out.

# %%
def throughput_curve(batch_sizes):
    """Dict: batch size -> training tokens per second of GPT(TINY)."""
    curve = {}
    for size in batch_sizes:
        model = GPT(TINY)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randint(0, TINY.vocab_size, (size, 64))

        def step():
            """One training step on the fixed batch."""
            model(x, x)[1].backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        curve[size] = x.numel() / time_steps(step, 10)
    return curve


print({size: round(speed) for size, speed in throughput_curve([1, 4, 16, 64]).items()})

# %% [markdown]
# ## ch08.e2: the slow loader
#
# Time the two parts separately. With the slow source, a large share of each step is waiting. The
# prefetcher fetches the next batch while the model computes, so the wait almost vanishes. That
# only works while loading is faster than computing; otherwise you need more workers.

# %%
def data_wait_share(source, steps=20):
    """Share of the step time spent inside source.get_batch, for a GPT(TINY) training step."""
    model = GPT(TINY)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    waiting = total = 0.0
    for i in range(steps + 2):
        start = time.perf_counter()
        x, y = source.get_batch("train", 16, 64)
        fetched = time.perf_counter()
        model(x, y)[1].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if i >= 2:  # skip warm-up steps
            waiting += fetched - start
            total += time.perf_counter() - start
    return waiting / total

# %% [markdown]
# ## ch08.e3: tuning Muon's learning rate
#
# Try values spread by factors of 10 first, then refine around the best one. Too small, and the
# model learns slowly. Too large, and the loss jumps around or blows up. A good value often
# carries over to a bigger model of the same shape; Chapter 09 explains when.

# %%
def best_muon_lr(lrs, steps=40):
    """Return (best muon_lr, {muon_lr: validation loss})."""
    losses = {}
    for lr in lrs:
        cfg = load_config(CONFIG, ["optim.name=muon+adamw", f"optim.muon_lr={lr}",
                                   f"train.max_steps={steps}"])
        losses[lr] = bench_config(cfg, data)["val_loss"]
    return min(losses, key=losses.get), losses


print(best_muon_lr([0.002, 0.02, 0.2]))

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    torch.manual_seed(0)
    run_checks(throughput_curve, data_wait_share, best_muon_lr)
