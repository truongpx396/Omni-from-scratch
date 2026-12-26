# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 24 exercises
#
# Fill in each `TODO`. Then run this file. Each check prints "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the order of the speedrun's stages.

# %%
STAGES = ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]

# %% [markdown]
# ## Exercise ch24.e1 (warm-up): read a report card
#
# Summarize a report card in one line, in exactly this format:
# `smoke run demo: omni 0.72, vision 0.70, text 0.88, WER 0.00, first audio 6 ms, 0.40 h, US$0.00`.
# Each group's score is its first entry.

# %%
def summarize(report):
    """One line: tier, run id, omni, vision, text, WER, first audio, hours, cost."""
    raise NotImplementedError("TODO: read report['scores'], ['latency'] and the totals")

# %% [markdown]
# ## Exercise ch24.e2 (core): plan an ablation
#
# To measure what stage S2 adds, rerun the speedrun without it. Which stages must run again, and
# which checkpoint does the stage after the removed one start from? Return (stages to rerun, the
# stage whose checkpoint the next stage starts from).

# %%
def ablation_plan(removed):
    """(stages to rerun after removing one, the stage the next one now starts from)."""
    raise NotImplementedError("TODO: every later stage depends on the one before it")

# %% [markdown]
# ## Exercise ch24.e3 (stretch): design your own tier
#
# A new tier often starts as an existing one with every stage's training scaled. Given a speedrun
# config (as a dict) and a factor, return a copy where each `train.max_steps=N` override becomes
# N × factor, rounded, at least 1. Leave everything else unchanged.

# %%
def scale_tier(spec, factor):
    """A copy of a speedrun config with every stage's max_steps override scaled."""
    raise NotImplementedError("TODO: rewrite the overrides that start with train.max_steps=")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
REPORT = {"tier": "smoke", "run_id": "demo", "wall_clock_hours": 0.4, "cost_usd": 0.0,
          "latency": {"first_audio_ms": 6.2, "first_token_ms": 1.0},
          "scores": {"omni": {"avqa_mini": 0.72}, "vision": {"vqa_mini": 0.7},
                     "text": {"ifeval_mini": 0.88, "safety_mini": 0.9},
                     "speech_in": {"wer": 0.0}, "speech_out": {"quality_proxy": 0.5}}}
SPEC = {"speedrun": {"tier": "smoke"},
        "stages": {"S1": {"config": "a.toml", "overrides": ["train.max_steps=800", "x.y=1"]},
                   "S6": {"items": 20}}}


def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    expected = ("smoke run demo: omni 0.72, vision 0.70, text 0.88, WER 0.00, first audio 6 ms, "
                "0.40 h, US$0.00")
    tests = {
        "e1": lambda: e1(REPORT) == expected,
        "e2": lambda: (e2("S2") == (["S3", "S4", "S5", "S6"], "S1")
                       and e2("S0") == (["S1", "S2", "S3", "S4", "S5", "S6"], None)),
        "e3": lambda: (e3(SPEC, 0.25)["stages"]["S1"]["overrides"]
                       == ["train.max_steps=200", "x.y=1"]
                       and SPEC["stages"]["S1"]["overrides"][0] == "train.max_steps=800"
                       and e3(SPEC, 0.0001)["stages"]["S1"]["overrides"][0] == "train.max_steps=1"),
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
    run_checks(summarize, ablation_plan, scale_tier)
