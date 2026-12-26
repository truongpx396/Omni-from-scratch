# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 21 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

from omni.omni_model.posttrain import vqa_reward  # noqa: E402
from omni.train.chat_template import render  # noqa: E402

# %% [markdown]
# ## ch21.e1: a spoken question about a picture
#
# The two placeholders are all the model sees of the user's turn; at training time each grows to
# its connector's slot count, and none of those slots is learned.

# %%
def spoken_picture_question(answer="two"):
    """The chat template of [user: image + audio, assistant: answer]."""
    return render([{"role": "user", "content": [{"type": "image"}, {"type": "audio"}]},
                   {"role": "assistant", "content": answer}])

# %% [markdown]
# ## ch21.e2: a mixture that keeps text
#
# The run with the best omni score lost a quarter of its text skill; the guard rules it out. In
# practice, try a few text shares and keep the smallest that passes the guard.

# %%
def best_mixture(runs, tolerance=0.05):
    """The weights of the best run that keeps text within tolerance."""
    kept = [r for r in runs if r["text_before"] - r["text_after"] <= tolerance]
    return max(kept, key=lambda r: r["omni"])["weights"] if kept else None

# %% [markdown]
# ## ch21.e3: a reward that likes short answers
#
# The bonus nudges the model toward the answer format without paying more than a fraction of a
# right answer. Make it too large and the model learns to answer "no" briefly to everything.

# %%
def short_answer_reward(response, gold, max_words=2):
    """vqa_reward plus 0.1 for an answer of at most max_words words."""
    return vqa_reward(response, gold) + (0.1 if len(response.split()) <= max_words else 0.0)

# %% [markdown]
# Run the checks on the three answers.

# %%
run_checks(spoken_picture_question, best_mixture, short_answer_reward)
