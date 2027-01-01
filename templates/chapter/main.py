# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter {{NUM}}: {{TITLE}}
#
# **In one sentence:** TODO(fill) say what you can do after this chapter.
#
# **Everyday analogy:** TODO(fill) compare the idea to something from daily life. Keep it short.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Raw data] --> B[Processing step]
#     B --> C[Model]
#     C --> D[Output]
#     classDef raw fill:#d9f2d9,stroke:#2e7d32
#     classDef step fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A raw
#     class B step
#     class C model
#     class D out
# ```
#
# TODO(fill) Say what the picture shows in one or two sentences.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | TODO(fill) |
# | **You need** | TODO(fill) |
# | **Reading time** | TODO(fill) |
# | **Compute** | TODO(fill) |
# | **Tracks** | TODO(fill) |

# %% [markdown]
# ## Setup
#
# We only need PyTorch. The seed makes your numbers match the expected outputs.

# %%
import torch

torch.manual_seed(0)

# %% [markdown]
# ## 1. TODO(fill) The first idea
#
# **Intuition.** TODO(fill) Explain the idea in plain words. Use one short paragraph.
#
# **A tiny example you can check by hand.** TODO(fill) Use numbers small enough for paper.

# %%
tiny = torch.tensor([1.0, 2.0, 3.0])  # TODO(fill) replace with the chapter's tiny example
print(tiny.sum())

# %% [markdown]
# **Expected output**
#
# ```text
# tensor(6.)
# ```

# %% [markdown]
# ## 2. Test against a reference
#
# Never trust your own code just because it runs. TODO(fill) Compare it with a trusted version
# and print the largest difference.

# %% [markdown]
# ## 3. The efficient version, measured
#
# TODO(fill) Show the faster version. Prove it computes the same thing. Then measure speed and
# memory against the simple version.

# %% [markdown]
# ## The whole chapter in one command
#
# The function below goes into `summary.py`. From a terminal, run
# `python summary.py --config configs/smoke.toml`.

# %% tags=["summary"]
def main(argv=None):
    """Run the chapter's key checks at the sizes in a config file."""
    import argparse

    from omni.core.config import load_config
    from omni.core.seed import seed_everything

    parser = argparse.ArgumentParser(description="Chapter {{NUM}}: {{TITLE}}")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.run.seed)
    print(f"{{ID}} smoke run with seed {cfg.run.seed}")  # TODO(fill) run the real checks

# %% [markdown]
# Run it here with the smoke config.

# %%
main(["--config", "configs/smoke.toml"])

# %% [markdown]
# **Expected output**
#
# ```text
# {{ID}} smoke run with seed 0
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | TODO(fill) | TODO(fill) | TODO(fill) |
# | TODO(fill) | TODO(fill) | TODO(fill) |
# | TODO(fill) | TODO(fill) | TODO(fill) |

# %% [markdown]
# ## Scale-up path
#
# - **At 10× the size:** TODO(fill) what changes.
# - **At 100× the size:** TODO(fill) what changes, and which chapter covers it.

# %% [markdown]
# ## Recap
#
# - TODO(fill) The first takeaway.
# - TODO(fill) The second takeaway.
# - TODO(fill) The third takeaway.
# - TODO(fill) The fourth takeaway.
# - TODO(fill) The fifth takeaway.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# ## Further reading
#
# - TODO(fill) Three links into `docs/resources.md`, each with one line on why it helps.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
