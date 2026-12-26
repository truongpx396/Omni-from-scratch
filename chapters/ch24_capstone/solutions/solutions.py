# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 24 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import STAGES, run_checks  # noqa: E402

# %% [markdown]
# ## ch24.e1: one line per run
#
# A line like this is what the leaderboard shows. Keep the numbers next to their costs: a better
# score that took ten times longer is a different result, not a better one.

# %%
def summarize(report):
    """One line: tier, run id, omni, vision, text, WER, first audio, hours, cost."""
    s = report["scores"]
    first = lambda group: next(iter(s[group].values()))  # noqa: E731
    return (f"{report['tier']} run {report['run_id']}: omni {first('omni'):.2f}, "
            f"vision {first('vision'):.2f}, text {first('text'):.2f}, "
            f"WER {s['speech_in']['wer']:.2f}, "
            f"first audio {report['latency']['first_audio_ms']:.0f} ms, "
            f"{report['wall_clock_hours']:.2f} h, US${report['cost_usd']:.2f}")

# %% [markdown]
# ## ch24.e2: an ablation plan
#
# Removing S2 means S3 starts from S1's checkpoint, and everything after it must run again; S0 and
# S1 can be reused, which is why the speedrun saves every stage.

# %%
def ablation_plan(removed):
    """(stages to rerun after removing one, the stage the next one now starts from)."""
    i = STAGES.index(removed)
    return STAGES[i + 1:], STAGES[i - 1] if i > 0 else None

# %% [markdown]
# ## ch24.e3: a new tier
#
# Scaling every stage keeps their balance. Next steps for a real tier: check the estimate against
# your budget, and grow the model with the compute-optimal rule rather than only the steps.

# %%
def scale_tier(spec, factor):
    """A copy of a speedrun config with every stage's max_steps override scaled."""
    new = copy.deepcopy(spec)
    for stage in new["stages"].values():
        stage["overrides"] = [
            f"train.max_steps={max(1, round(int(o.split('=')[1]) * factor))}"
            if o.startswith("train.max_steps=") else o for o in stage.get("overrides", [])]
    return new

# %% [markdown]
# Run the checks on the three answers.

# %%
run_checks(summarize, ablation_plan, scale_tier)
