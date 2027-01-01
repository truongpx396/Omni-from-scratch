# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 22 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the harness and the likelihood scorer from the chapter.

# %%
from types import SimpleNamespace

import torch

from omni.eval.harness import Bundle, run_task
from omni.eval.tasks.core_mini import choice_logprob  # noqa: F401
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.tokenizers.bpe import BPETokenizer

# %% [markdown]
# ## Exercise ch22.e1 (warm-up): add a task
#
# Write a task that asks "Is N even or odd?" for N from 0 to 19, and scores the model by likelihood:
# it is right when `choice_logprob` ranks the true word ("even" or "odd") higher. Return
# `{"parity_mini": accuracy}`. The checks pass your task to `run_task` as a module-like object.

# %%
def parity_run(bundle, n=None):
    """{"parity_mini": accuracy} over the numbers 0 to 19 (or the first n)."""
    raise NotImplementedError("TODO: a context like 'Is 4 even or odd? It is', two choices")


PARITY = SimpleNamespace(NAME="parity-mini", MODEL_KINDS={"text", "chat"}, GROUP="text",
                         run=parity_run)

# %% [markdown]
# ## Exercise ch22.e2 (core): a bootstrap confidence interval
#
# Given a list of per-item results (True or False), resample the list with replacement `iters`
# times, compute the accuracy of each resample, and return the values below which 2.5% and 97.5%
# of them fall. Use `random.Random(seed)` so the answer repeats.

# %%
def bootstrap_interval(correct, iters=2000, level=0.95, seed=0):
    """(low, high) accuracy bounds of a bootstrap interval."""
    raise NotImplementedError("TODO: resample, sort the accuracies, read off two of them")

# %% [markdown]
# ## Exercise ch22.e3 (stretch): a judge's position bias
#
# Open-ended answers are often scored by a judge model that picks the better of two answers. Judges
# tend to prefer the answer shown first. `position_bias` asks the judge about each pair in both
# orders and returns the share of pairs where the verdict follows the position instead of the
# answer. `fair_verdict` asks both orders and returns the winner only if both agree, else "tie".

# %%
def position_bias(judge, pairs):
    """Share of (question, a, b) pairs whose winner changes when a and b swap places."""
    raise NotImplementedError("TODO: judge(q, a, b) and judge(q, b, a) must name the same answer")


def fair_verdict(judge, question, a, b):
    """'a', 'b' or 'tie': the winner in both orders, or a tie."""
    raise NotImplementedError("TODO: ask both orders")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def biased_judge(question, first, second):
    """A judge that prefers the longer answer, unless the two are close, then the first one."""
    if abs(len(first) - len(second)) <= 3:
        return "first"
    return "first" if len(first) > len(second) else "second"


def tiny_bundle():
    """A random tiny text model, just to run a task end to end."""
    torch.manual_seed(0)
    tok = BPETokenizer.train("Is 4 even or odd? It is even. Is 3 even or odd? It is odd. " * 5, 280)
    model = ModernGPT(ModernConfig(vocab_size=tok.vocab_size, seq_len=64, d_model=32, n_layers=1,
                                   n_heads=4))
    return Bundle("text", model.eval(), tok, None, None)


def check_parity():
    """The task runs through the harness and returns an accuracy."""
    result = run_task(tiny_bundle(), PARITY, n=6)
    score = result["scores"]["parity_mini"]
    return result["group"] == "text" and 0.0 <= score <= 1.0 and score * 6 == round(score * 6)

# %% [markdown]
# The other checks, and the function that runs them all.

# %%
def check_bootstrap(fn):
    """Bounds are ordered, repeatable, and collapse when every item agrees."""
    half = [True, False] * 20
    low, high = fn(half)
    return (fn([True] * 30) == (1.0, 1.0) and low < 0.5 < high and fn(half) == (low, high)
            and 0.25 < low and high < 0.75)


def check_judge(bias_fn, verdict_fn):
    """The biased judge flips on close pairs only; the fair verdict ties them."""
    pairs = [("q", "short", "a much longer answer"), ("q", "abcd", "abce"), ("q", "xyz", "xyw")]
    return (abs(bias_fn(biased_judge, pairs) - 2 / 3) < 1e-9
            and verdict_fn(biased_judge, *pairs[0]) == "b"
            and verdict_fn(biased_judge, *pairs[1]) == "tie")


def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    tests = {"e1": e1, "e2": lambda: check_bootstrap(e2), "e3": lambda: check_judge(*e3)}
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
    run_checks(check_parity, bootstrap_interval, (position_bias, fair_verdict))
