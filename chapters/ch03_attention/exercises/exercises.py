# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 03 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the tiny 3-word example from section 2 of the chapter.

# %%
import torch

WORDS = ["the", "cat", "sat"]
x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
weights = torch.softmax(x @ x.T, dim=-1)

# %% [markdown]
# ## Exercise ch03.e1 (warm-up): who does "cat" listen to?
#
# Look at row 1 of `weights`. Return the set of words that "cat" gives the **highest** weight
# to. If two words tie, return both. Then explain the result in one sentence.

# %%
def most_attended_by_cat():
    """Return the set of words with the largest weight in the 'cat' row."""
    raise NotImplementedError("TODO: read weights[1] and find the largest value(s)")

# %% [markdown]
# ## Exercise ch03.e2 (core): a sliding-window mask
#
# Some models let each word see only the last `w` words, including itself. This saves memory
# on long inputs. Return a bool grid where entry (i, j) is True when `0 <= i - j < w`.
#
# Example with 4 words and `w = 2`: word 3 may look at words 2 and 3 only.

# %%
def sliding_window_mask(n_tokens, w):
    """Return a bool (n_tokens, n_tokens) grid: True where 0 <= i - j < w."""
    raise NotImplementedError("TODO: start from a causal mask, then remove the old words")

# %% [markdown]
# ## Exercise ch03.e3 (stretch): far-away words count less
#
# Add a penalty to each score that grows with distance: `score - slope * (i - j)`. Keep the
# causal mask too. With `slope = 0` you must get plain causal attention. With a huge slope,
# each word should listen almost only to itself. This idea is called ALiBi, short for
# "attention with linear biases".

# %%
def attention_with_distance_penalty(q, k, v, slope):
    """Causal attention where each score is reduced by slope * (i - j)."""
    raise NotImplementedError("TODO: build the penalty grid and add it to the scores")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    import math

    def attention(q, k, v, mask):
        """Plain causal attention, used as the reference answer."""
        scores = (q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))).masked_fill(~mask, float("-inf"))
        return torch.softmax(scores, dim=-1) @ v

    results = {}
    try:
        results["e1"] = e1() == {"cat", "sat"}
    except NotImplementedError:
        results["e1"] = None
    try:
        expected = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]).bool()
        causal = torch.ones(6, 6, dtype=torch.bool).tril()
        results["e2"] = torch.equal(e2(4, 2), expected) and torch.equal(e2(6, 6), causal)
    except NotImplementedError:
        results["e2"] = None
    try:
        torch.manual_seed(0)
        q, k, v = (torch.randn(1, 6, 4) for _ in range(3))
        plain = attention(q, k, v, torch.ones(6, 6, dtype=torch.bool).tril())
        results["e3"] = (torch.allclose(e3(q, k, v, 0.0), plain, atol=1e-5)
                         and torch.allclose(e3(q, k, v, 1e4), v, atol=1e-3))
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(most_attended_by_cat, sliding_window_mask, attention_with_distance_penalty)
