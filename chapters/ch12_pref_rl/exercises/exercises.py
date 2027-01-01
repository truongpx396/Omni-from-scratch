# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 12 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the reward from the chapter.

# %%
import math

import torch

from omni.train.rewards import math_reward

# %% [markdown]
# ## Exercise ch12.e1 (warm-up): where do the answers part ways?
#
# A chosen and a rejected answer to the same problem often share most of their tokens. Return the
# position of the first token where they differ. If one is a prefix of the other, return the
# shorter length. This is where the signal of direct preference optimization (DPO) really lives.

# %%
def first_difference(chosen, rejected):
    """Index of the first position where two token lists differ."""
    raise NotImplementedError("TODO: walk both lists together")

# %% [markdown]
# ## Exercise ch12.e2 (core): a length penalty
#
# Long answers cost time, and group relative policy optimization (GRPO) can drift toward them. Subtract `weight` for every token beyond
# `limit` from the reward. Answers at or under the limit keep their reward.

# %%
def length_penalized(text, gold, n_tokens, limit=12, weight=0.05):
    """math_reward minus weight per token over the limit."""
    raise NotImplementedError("TODO: math_reward(text, gold) - weight * tokens over the limit")

# %% [markdown]
# ## Exercise ch12.e3 (stretch): a sequence-level loss
#
# Group sequence policy optimization (GSPO) computes one ratio per answer: the exponential of the mean, over the answer's tokens, of
# `logp - old_logp`. It clips that ratio to [1 − clip, 1 + clip] and takes the smaller of the
# plain and clipped gains, like proximal policy optimization (PPO). Return minus the mean gain over answers.

# %%
def gspo_loss(logp, old_logp, adv, mask, clip=0.2):
    """Sequence-level clipped policy loss; logp, old_logp and mask are (N, T), adv is (N,)."""
    raise NotImplementedError("TODO: one ratio per answer, then the clipped gain")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def check_gspo(loss_fn):
    """Ratio 1 gives -mean(adv); a large ratio is clipped for positive advantages."""
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    logp, adv = torch.zeros(2, 3), torch.tensor([1.0, -1.0])
    plain = loss_fn(logp, logp, adv, mask).item()
    shifted = logp + torch.tensor([[0.5, 0.5, 9.0], [0.0, 0.0, 0.0]])  # padding must not count
    clipped = loss_fn(shifted, logp, adv, mask).item()
    return math.isclose(plain, 0.0, abs_tol=1e-6) and math.isclose(clipped, -0.1, abs_tol=1e-5)


def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    tests = {
        "e1": lambda: (e1([5, 6, 7, 8], [5, 6, 9]) == 2 and e1([1, 2], [1, 2, 3]) == 2
                       and e1([4], [5]) == 0),
        "e2": lambda: (e2("#### 7", 7, 10) == math_reward("#### 7", 7)
                       and math.isclose(e2("#### 7", 7, 20), math_reward("#### 7", 7) - 0.4)),
        "e3": lambda: check_gspo(e3),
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
    run_checks(first_difference, length_penalized, gspo_loss)
