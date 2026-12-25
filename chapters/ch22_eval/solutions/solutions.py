# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 22 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
import exercises  # noqa: E402

from omni.eval.tasks.core_mini import choice_logprob  # noqa: E402

# %% [markdown]
# ## ch22.e1: a new task
#
# A task is just `run`, plus two labels. Because the harness only needs `MODEL_KINDS`, `GROUP` and
# `run`, a new benchmark is a few lines. The care goes into the data: held-out, fixed, and scored by
# a rule anyone can check.

# %%
def parity_run(bundle, n=None):
    """{"parity_mini": accuracy} over the numbers 0 to 19 (or the first n)."""
    numbers, right = list(range(20))[:n], 0
    for number in numbers:
        context = f"Is {number} even or odd? It is"
        even, odd = (choice_logprob(bundle.model, bundle.tok, context, word)
                     for word in ("even", "odd"))
        right += (even > odd) == (number % 2 == 0)
    return {"parity_mini": right / len(numbers)}

# %% [markdown]
# ## ch22.e2: a bootstrap interval
#
# With 40 items half right, the interval spans about 35% to 65%: one benchmark of that size cannot
# tell 50% from 60%. More items narrow it in proportion to one over the square root of their count.

# %%
def bootstrap_interval(correct, iters=2000, level=0.95, seed=0):
    """(low, high) accuracy bounds of a bootstrap interval."""
    rng = random.Random(seed)
    scores = sorted(sum(rng.choices(correct, k=len(correct))) / len(correct)
                    for _ in range(iters))
    tail = (1 - level) / 2
    return scores[int(tail * iters)], scores[int((1 - tail) * iters) - 1]

# %% [markdown]
# ## ch22.e3: position bias
#
# The example judge decides clear cases on content but close ones by position, as real judge
# models often do. Asking both orders and calling disagreements a tie removes the position effect
# at twice the cost.

# %%
def position_bias(judge, pairs):
    """Share of (question, a, b) pairs whose winner changes when a and b swap places."""
    flips = 0
    for question, a, b in pairs:
        winner_first = a if judge(question, a, b) == "first" else b
        winner_swapped = b if judge(question, b, a) == "first" else a
        flips += winner_first != winner_swapped
    return flips / len(pairs)


def fair_verdict(judge, question, a, b):
    """'a', 'b' or 'tie': the winner in both orders, or a tie."""
    first = "a" if judge(question, a, b) == "first" else "b"
    swapped = "b" if judge(question, b, a) == "first" else "a"
    return first if first == swapped else "tie"

# %% [markdown]
# Run the checks on the three answers.

# %%
exercises.parity_run = parity_run
exercises.PARITY.run = parity_run
exercises.run_checks(exercises.check_parity, bootstrap_interval, (position_bias, fair_verdict))
