# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 08 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the benchmark tools from the chapter, a tiny model and a data source.

# %%
import time

import torch

from omni.bench.harness import bench_config, prepare_data, time_steps  # noqa: F401
from omni.core.config import load_config
from omni.core.paths import REPO_ROOT
from omni.data.prefetch import Prefetcher  # noqa: F401
from omni.nn.gpt import GPTConfig

CONFIG = REPO_ROOT / "chapters/ch08_efficiency/configs/smoke.toml"
data = prepare_data(load_config(CONFIG, [f"run.out_dir={REPO_ROOT / 'runs'}"]))
TINY = GPTConfig(vocab_size=data.meta["vocab_size"], seq_len=64, d_model=128, n_layers=2,
                 n_heads=4)

# %% [markdown]
# ## Exercise ch08.e1 (warm-up): speed against batch size
#
# Train `GPT(TINY)` on random batches of shape (batch size, 64). For each batch size, return the
# training tokens per second. Use `time_steps` from the chapter.

# %%
def throughput_curve(batch_sizes):
    """Dict: batch size -> training tokens per second of GPT(TINY)."""
    raise NotImplementedError("TODO: build a step for each batch size and time it")

# %% [markdown]
# ## Exercise ch08.e2 (core): find the slow loader
#
# A training step has two parts: get a batch, then compute. Return the share of the time spent
# waiting for `source.get_batch("train", 16, 64)`, over `steps` steps. Then check what happens
# when you wrap the slow source in a `Prefetcher`.

# %%
class SlowData:
    """The real data, but every batch takes 5 extra milliseconds."""

    def get_batch(self, *args):
        """Wait, then return a real batch."""
        time.sleep(0.005)
        return data.get_batch(*args)


def data_wait_share(source, steps=20):
    """Share of the step time spent inside source.get_batch, for a GPT(TINY) training step."""
    raise NotImplementedError("TODO: time get_batch and the whole step separately")

# %% [markdown]
# ## Exercise ch08.e3 (stretch): tune Muon's learning rate
#
# Muon has its own learning rate, `optim.muon_lr`. Train with each value for 40 steps, using
# `bench_config` and the config `CONFIG` with `optim.name=muon+adamw`. Return the best value and
# a dict of validation losses.

# %%
def best_muon_lr(lrs, steps=40):
    """Return (best muon_lr, {muon_lr: validation loss})."""
    raise NotImplementedError("TODO: one bench_config run per learning rate")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        curve = e1([1, 32])
        results["e1"] = set(curve) == {1, 32} and curve[32] > 1.5 * curve[1] > 0
    except NotImplementedError:
        results["e1"] = None
    try:
        slow, fast = e2(SlowData()), e2(Prefetcher(SlowData()))
        results["e2"] = 0 <= fast < 0.5 * slow and 0.1 < slow < 1
    except NotImplementedError:
        results["e2"] = None
    try:
        best, losses = e3([0.002, 0.02, 2.0])
        results["e3"] = (set(losses) == {0.002, 0.02, 2.0} and losses[best] == min(losses.values())
                         and losses[2.0] > losses[best])
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    torch.manual_seed(0)
    run_checks(throughput_curve, data_wait_share, best_muon_lr)
