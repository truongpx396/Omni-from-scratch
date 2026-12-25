# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 07 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the helpers and the checks from the exercises file.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks, with_edits  # noqa: E402

from omni.data.pipeline.dedup import jaccard, near_duplicates, shingles  # noqa: E402

# %% [markdown]
# ## ch07.e1: a digit rule
#
# Count only non-space characters, so line breaks and spaces do not water the share down. Before
# you add such a rule to the defaults, run it on the sample and read what it removes.

# %%
def too_many_digits(doc, limit=0.2):
    """True if the share of digits among non-space characters is above `limit`."""
    chars = [ch for ch in doc if not ch.isspace()]
    return bool(chars) and sum(ch.isdigit() for ch in chars) / len(chars) > limit

# %% [markdown]
# ## ch07.e2: edits until a copy is missed
#
# Each edit breaks up to 5 shingles, so the true overlap falls a little with every edit. A strict
# threshold of 0.9 gives up first. But a looser threshold of 0.7 alone finds nothing more!
# Locality-sensitive hashing (LSH) only compares a pair if one band matches. With 16 bands of 8 rows, a pair at 0.8 overlap gets compared
# about 96% of the time, but a pair at 0.7 only about 60%. Here one unlucky miss at 0.81 stops the
# search. More, shorter bands (32 bands of 4 rows) compare more pairs, so the loose threshold works.
# They cost more comparisons, so pick the band count to match the threshold.

# %%
def edits_until_missed(doc, threshold=0.8, bands=16):
    """Smallest number of edits for which the near-duplicate finder misses the pair."""
    n = 0
    while near_duplicates([doc, with_edits(doc, n)], threshold, bands=bands):
        n += 1
    return n


doc = " ".join(f"word{i}" for i in range(400))
for t, bands in [(0.9, 16), (0.8, 16), (0.7, 16), (0.7, 32)]:
    n = edits_until_missed(doc, t, bands)
    overlap = jaccard(shingles(doc), shingles(with_edits(doc, n)))
    print(f"threshold {t}, {bands} bands: missed after {n} edits (true overlap {overlap:.2f})")

# %% [markdown]
# ## ch07.e3: epoch-capped mixing
#
# This is "water filling". Cap the sources that want too much, then share the spare tokens among
# the rest by weight. A source can hit its cap only after receiving spare tokens, so repeat until
# nothing changes. Here math is capped at 4 × 1 billion tokens, and web and code absorb the rest.

# %%
def epoch_capped_shares(weights, available, budget, max_epochs=4):
    """Shares of `budget` tokens per source, with no source repeated more than max_epochs."""
    cap = {k: max_epochs * available[k] for k in weights}
    fixed = {}
    while True:
        free = {k: w for k, w in weights.items() if k not in fixed}
        left = budget - sum(fixed.values())
        total = sum(free.values())
        want = {k: left * w / total for k, w in free.items()}
        over = {k: cap[k] for k, v in want.items() if v > cap[k]}
        if not over:
            return {k: v / budget for k, v in {**fixed, **want}.items()}
        fixed.update(over)


print(epoch_capped_shares({"web": 0.7, "math": 0.1, "code": 0.2},
                          {"web": 100e9, "math": 1e9, "code": 10e9}, budget=100e9))

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(too_many_digits, edits_until_missed, epoch_capped_shares)
