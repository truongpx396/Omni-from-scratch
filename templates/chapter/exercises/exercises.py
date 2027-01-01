# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter {{NUM}} exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# ## Exercise {{ID}}.e1 (warm-up): TODO(fill) title
#
# TODO(fill) Describe a small task that checks the main idea.

# %%
def exercise_1():
    """TODO(fill) one-line description of what to return."""
    raise NotImplementedError("TODO: your code here")

# %% [markdown]
# ## Exercise {{ID}}.e2 (core): TODO(fill) title
#
# TODO(fill) Describe the core task.

# %%
def exercise_2():
    """TODO(fill) one-line description of what to return."""
    raise NotImplementedError("TODO: your code here")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2):
    """Check the exercises and print a short report."""
    results = {}
    for name, fn in (("e1", e1), ("e2", e2)):
        try:
            results[name] = fn() is not None  # TODO(fill) a real check
        except NotImplementedError:
            results[name] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(exercise_1, exercise_2)
