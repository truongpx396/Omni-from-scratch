# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 17 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the speech tools from the chapter.

# %%
import torch

from omni.audio.delay_pattern import build_delay  # noqa: F401
from omni.data.multimodal.synth_speech import speak  # noqa: F401

# %% [markdown]
# ## Exercise ch17.e1 (warm-up): draw the delay pattern
#
# Return one string per codebook for K codebooks and T frames: the frame letter and codebook number
# where a code sits ("a0", "b1", …) and "··" for padding, separated by spaces. Frames are named
# a, b, c, ….

# %%
def draw_delay(n_codebooks, n_frames):
    """Rows of the delay pattern, such as ['a0 b0 ·· ··', '·· a1 b1 ··'] style strings."""
    raise NotImplementedError("TODO: codebook k's code for frame t sits at step t + k")

# %% [markdown]
# ## Exercise ch17.e2 (core): a speaking-rate control
#
# Make the built-in voice speak faster or slower: scale every duration (letters, gaps, word gaps)
# by 1 / speed. Then build the Thinker's input with a rate token in front: "rate2 stop go" for
# speed 2. Trained on such inputs, the Talker learns to follow the token.

# %%
def speak_at(text, speed=1.0):
    """The built-in voice at a speaking rate: durations scaled by 1 / speed."""
    raise NotImplementedError("TODO: call speak with scaled letter, gap and word_gap")


def with_rate(text, speed):
    """The Thinker's input with a rate token in front: 'rate<speed>' then the text."""
    raise NotImplementedError("TODO: a word like rate2 or rate0.5, then the text")

# %% [markdown]
# ## Exercise ch17.e3 (stretch): the depth-transformer layout
#
# Moshi and Qwen3-Omni predict a frame's codebooks one after another with a small **depth
# transformer**, instead of the delay pattern. Its training order is frame by frame: all K codes of
# frame 0, then all of frame 1, and so on. Write the flattening (K, T) -> (T × K,) and its inverse.

# %%
def flatten_frames(codes):
    """(K, T) codes -> (T * K,) in frame order: frame 0's K codes, then frame 1's, ..."""
    raise NotImplementedError("TODO: transpose, then flatten")


def unflatten_frames(sequence, n_codebooks):
    """The inverse of flatten_frames."""
    raise NotImplementedError("TODO: reshape to (T, K), then transpose")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        results["e1"] = (e1(3, 3) == ["a0 b0 c0 ·· ··", "·· a1 b1 c1 ··", "·· ·· a2 b2 c2"]
                         and e1(1, 2) == ["a0 b0"])
    except NotImplementedError:
        results["e1"] = None
    speak_fn, rate_fn = e2
    try:
        normal, fast = len(speak_fn("stop go", 1.0)), len(speak_fn("stop go", 2.0))
        results["e2"] = (fast < 0.65 * normal and len(speak_fn("stop go", 0.5)) > 1.6 * normal
                         and rate_fn("stop go", 2) == "rate2 stop go")
    except NotImplementedError:
        results["e2"] = None
    flatten, unflatten = e3
    try:
        codes = torch.tensor([[1, 2, 3], [4, 5, 6]])
        results["e3"] = (flatten(codes).tolist() == [1, 4, 2, 5, 3, 6]
                         and torch.equal(unflatten(flatten(codes), 2), codes))
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(draw_delay, (speak_at, with_rate), (flatten_frames, unflatten_frames))
