# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 21 exercises
#
# Fill in each `TODO`. Then run this file. Each check prints "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: Chapter 11's chat template and this chapter's reward.

# %%
from omni.omni_model.posttrain import vqa_reward
from omni.train.chat_template import render

# %% [markdown]
# ## Exercise ch21.e1 (warm-up): a spoken question about a picture
#
# Build the messages of a conversation where the user sends a picture and then speaks a question
# (no typed text), and the assistant answers "two". Return the rendered template.

# %%
def spoken_picture_question(answer="two"):
    """The chat template of [user: image + audio, assistant: answer]."""
    raise NotImplementedError("TODO: content parts {'type': 'image'} and {'type': 'audio'}")

# %% [markdown]
# ## Exercise ch21.e2 (core): a mixture that keeps text
#
# You tried several mixtures. Each run records its weights, the text score before and after, and
# an omni score (the average of the other kinds). Return the weights of the run with the best omni
# score among those whose text drop stays within the tolerance; None if no run qualifies.

# %%
def best_mixture(runs, tolerance=0.05):
    """The weights of the best run that keeps text within tolerance."""
    raise NotImplementedError("TODO: filter by text drop, then take the highest omni score")

# %% [markdown]
# ## Exercise ch21.e3 (stretch): a reward that also likes short answers
#
# Reinforcement learning optimizes exactly what you reward. Write a reward for scene questions:
# 1.0 for the right answer, plus a bonus of 0.1 if the answer has at most `max_words` words. A
# wrong short answer gets only the bonus, which is why the bonus must stay small.

# %%
def short_answer_reward(response, gold, max_words=2):
    """vqa_reward plus 0.1 for an answer of at most max_words words."""
    raise NotImplementedError("TODO: vqa_reward(response, gold) + the bonus")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
RUNS = [
    {"weights": {"text": 0.1, "image": 0.9}, "text_before": 0.8, "text_after": 0.6, "omni": 0.9},
    {"weights": {"text": 0.3, "image": 0.7}, "text_before": 0.8, "text_after": 0.77, "omni": 0.7},
    {"weights": {"text": 0.5, "image": 0.5}, "text_before": 0.8, "text_after": 0.8, "omni": 0.6},
]


def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    expected = ("<|im_start|>user\n<|image|><|audio|><|im_end|>\n"
                "<|im_start|>assistant\ntwo<|im_end|>\n")
    tests = {
        "e1": lambda: e1() == expected,
        "e2": lambda: e2(RUNS) == {"text": 0.3, "image": 0.7} and e2(RUNS[:1]) is None,
        "e3": lambda: (abs(e3("Two.", "two") - 1.1) < 1e-9 and abs(e3("three", "two") - 0.1) < 1e-9
                       and e3("there are two of them", "two") == 0.0),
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
    _ = (render, vqa_reward)  # the solutions use both
    run_checks(spoken_picture_question, best_mixture, short_answer_reward)
