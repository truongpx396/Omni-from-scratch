# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter {{NUM}} solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

# %% [markdown]
# ## {{ID}}.e1
#
# TODO(fill) Explain the answer in two or three sentences.

# %%
def exercise_1():
    """TODO(fill) the worked answer."""
    return 1

# %% [markdown]
# ## {{ID}}.e2
#
# TODO(fill) Explain the answer in two or three sentences.

# %%
def exercise_2():
    """TODO(fill) the worked answer."""
    return 2

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(exercise_1, exercise_2)
