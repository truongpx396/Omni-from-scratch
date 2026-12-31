# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 07 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the filter and deduplication tools from the chapter.

# %%
from omni.data.pipeline.dedup import jaccard, near_duplicates, shingles  # noqa: F401
from omni.data.pipeline.filters import quality_reason  # noqa: F401

# %% [markdown]
# ## Exercise ch07.e1 (warm-up): a rule of your own
#
# Pages full of phone numbers, prices and dates are rarely good teaching text. Write a rule: return
# True when more than `limit` of the non-space characters are digits.

# %%
def too_many_digits(doc, limit=0.2):
    """True if the share of digits among non-space characters is above `limit`."""
    raise NotImplementedError("TODO: count digits and non-space characters, then compare")

# %% [markdown]
# ## Exercise ch07.e2 (core): how many edits until a copy is missed?
#
# `with_edits(doc, n)` changes n words spread across a document. Find the smallest n for which
# `near_duplicates([doc, with_edits(doc, n)], threshold, bands=bands)` finds no pair. Then compare
# settings. Does a looser threshold alone find more? What do more bands change?

# %%
def with_edits(doc, n):
    """Replace n evenly spread words of `doc` with new words."""
    words = doc.split()
    for j in range(n):
        words[j * len(words) // max(n, 1)] = f"edit{j}"
    return " ".join(words)


def edits_until_missed(doc, threshold=0.8, bands=16):
    """Smallest number of edits for which the near-duplicate finder misses the pair."""
    raise NotImplementedError("TODO: try n = 0, 1, 2, ... until near_duplicates returns no pair")

# %% [markdown]
# ## Exercise ch07.e3 (stretch): mixing with too little data
#
# Repeating a source more than about 4 times stops helping. So cap each source at `max_epochs`
# times its available tokens. Give the tokens a capped source cannot use to the other sources, in
# proportion to their weights, and repeat until no source is over its cap. Return the final shares.

# %%
def epoch_capped_shares(weights, available, budget, max_epochs=4):
    """Shares of `budget` tokens per source, with no source repeated more than max_epochs."""
    raise NotImplementedError("TODO: cap, hand the excess to uncapped sources, and repeat")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        prose = "The cell divides in two, and each half copies the plan of the whole."
        results["e1"] = (e1("Call 555 1234 or 555 9876 now") and not e1(prose)
                         and e1("Price 12 dollars", limit=0.1) and not e1("Price 12 dollars"))
    except NotImplementedError:
        results["e1"] = None
    try:
        doc = " ".join(f"word{i}" for i in range(400))
        n_loose, n_strict = e2(doc, 0.7, bands=32), e2(doc, 0.9)
        found = [bool(near_duplicates([doc, with_edits(doc, n)], 0.8)) for n in range(30)]
        n_mid = found.index(False)
        results["e2"] = e2(doc, 0.8) == n_mid and n_strict < n_mid < n_loose
    except NotImplementedError:
        results["e2"] = None
    try:
        shares = e3({"web": 0.7, "math": 0.1, "code": 0.2},
                    {"web": 100e9, "math": 1e9, "code": 10e9}, budget=100e9)
        want = {"web": 0.7 + 0.06 * 7 / 9, "math": 0.04, "code": 0.2 + 0.06 * 2 / 9}
        tight = e3({"a": 0.5, "b": 0.5}, {"a": 1e9, "b": 2e9}, budget=10e9)
        results["e3"] = (all(abs(shares[k] - want[k]) < 1e-6 for k in want)
                         and abs(tight["a"] - 0.4) < 1e-6 and abs(tight["b"] - 0.6) < 1e-6)
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(too_many_digits, edits_until_missed, epoch_capped_shares)
