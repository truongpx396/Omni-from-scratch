# %% [markdown]
# # Chapter 99: Adding numbers
#
# **In one sentence:** you will add two numbers with a tiny function.
#
# **Everyday analogy:** it is like putting two piles of apples together. Then you count them.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You need** | nothing but Python |
# | **Tracks** | required for every track |

# %% [markdown]
# ## 1. A tiny example
#
# Two apples plus three apples make five apples. The function below does the same thing.

# %% tags=["summary", "export=omni/demo/adder.py"]
def add(a, b):
    """Return the sum of a and b."""
    return a + b


# %% [markdown]
# Run it on the example from above.

# %%
print(f"2 + 3 = {add(2, 3)}")

# %% [markdown]
# **Expected output**
#
# ```text
# 2 + 3 = 5
# ```
#
# ## 2. The whole chapter in one command
#
# The function below goes into `summary.py`.


# %% tags=["summary"]
def main(argv=None):
    """Print the example sum."""
    import argparse

    parser = argparse.ArgumentParser(description="Chapter 99: adding numbers")
    parser.add_argument("--config", default="configs/smoke.toml")
    parser.parse_args(argv)
    print(f"2 + 3 = {add(2, 3)}")


# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | Wrong sum | Typo in the operator | Test against Python's `+` |
#
# ## Scale-up path
#
# - **At 10× the numbers:** the same function still works.
#
# ## Recap
#
# - Two piles of apples combine into one pile.
# - A function can do the counting for you.
# - Small examples are easy to check by hand.
# - Tests compare your code with a trusted answer.
# - The summary script runs the whole chapter.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute).
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
