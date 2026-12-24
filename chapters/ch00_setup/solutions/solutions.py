# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 00 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the paths and the checks from the exercises file.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import PILOT_CONFIG, run_checks  # noqa: E402

# %% [markdown]
# ## ch00.e1: which track fits?
#
# PyTorch reports each GPU's memory in bytes. We convert to gigabytes and ask the doctor. On a
# laptop without a graphics card the list is empty, so the answer is "laptop".

# %%
def my_track():
    """Return the id of the track the doctor recommends for this machine."""
    import torch

    from omni.cli.doctor import recommend_track

    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    memory = [torch.cuda.get_device_properties(i).total_memory / 1e9 for i in range(count)]
    return recommend_track(memory)["id"]

# %% [markdown]
# ## ch00.e2: override a config value
#
# Overrides are plain strings. On the command line they follow the script name, for example
# `python summary.py model.d_model=64 model.n_heads=8`.

# %%
def wider_pilot_config():
    """Load PILOT_CONFIG with model.d_model=64 and model.n_heads=8."""
    from omni.core.config import load_config

    return load_config(PILOT_CONFIG, ["model.d_model=64", "model.n_heads=8"])

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(my_track, wider_pilot_config)
