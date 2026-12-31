# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 00 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 10 minutes before you peek.

# %% [markdown]
# Setup: the paths these exercises use.

# %%
from omni.core.paths import REPO_ROOT

CHAPTERS = REPO_ROOT / "chapters"
PILOT_CONFIG = CHAPTERS / "ch03_attention" / "configs" / "smoke.toml"

# %% [markdown]
# ## Exercise ch00.e1 (warm-up): which track fits your machine?
#
# Run the doctor, and return the id of the recommended track: "laptop", "single_gpu" or
# "scale_up". Hint: `omni.cli.doctor.recommend_track` takes the memory of each GPU in gigabytes.
# Without a GPU, that is an empty list.

# %%
def my_track():
    """Return the id of the track the doctor recommends for this machine."""
    raise NotImplementedError("TODO: find your GPUs' memory, then call recommend_track")

# %% [markdown]
# ## Exercise ch00.e2 (core): override a config value
#
# Load the pilot chapter's smoke config with two overrides: width 64 and 8 heads. Return the loaded
# config. You only need `load_config` and two `section.key=value` strings.

# %%
def wider_pilot_config():
    """Load PILOT_CONFIG with model.d_model=64 and model.n_heads=8."""
    raise NotImplementedError("TODO: call load_config with a list of overrides")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2):
    """Check both exercises and print a short report."""
    results = {}
    try:
        results["e1"] = e1() in {"laptop", "single_gpu", "scale_up"}
    except NotImplementedError:
        results["e1"] = None
    try:
        cfg = e2()
        results["e2"] = (cfg.model.d_model, cfg.model.n_heads) == (64, 8)
    except NotImplementedError:
        results["e2"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(my_track, wider_pilot_config)
