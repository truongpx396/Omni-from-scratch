# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 17 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

from omni.data.multimodal.synth_speech import speak  # noqa: E402

# %% [markdown]
# ## ch17.e1: the delay pattern, drawn
#
# T frames with K codebooks take T + K − 1 steps: K − 1 more than the number of frames. That is the
# whole cost of the delay pattern, and it is paid once per answer, not once per frame.

# %%
def draw_delay(n_codebooks, n_frames):
    """Rows of the delay pattern, such as ['a0 b0 ·· ··', '·· a1 b1 ··'] style strings."""
    steps = n_frames + n_codebooks - 1
    rows = []
    for k in range(n_codebooks):
        cells = ["··"] * steps
        for t in range(n_frames):
            cells[t + k] = f"{chr(ord('a') + t)}{k}"
        rows.append(" ".join(cells))
    return rows


print("\n".join(draw_delay(4, 3)))

# %% [markdown]
# ## ch17.e2: speaking rate
#
# Scaling every duration keeps the rhythm and changes only the speed. With mixed speeds in training
# and the rate word in the Thinker's input, the Talker can only predict the right frame count by
# reading that word, so it learns to obey it. Qwen-Omni and others control speaking style the same
# way, with instructions in the input.

# %%
def speak_at(text, speed=1.0):
    """The built-in voice at a speaking rate: durations scaled by 1 / speed."""
    return speak(text, letter=0.1 / speed, gap=0.02 / speed, word_gap=0.15 / speed)


def with_rate(text, speed):
    """The Thinker's input with a rate token in front: 'rate<speed>' then the text."""
    return f"rate{speed:g} {text}"


print(len(speak_at("stop go", 1.0)) / 16000, len(speak_at("stop go", 2.0)) / 16000, "seconds")

# %% [markdown]
# ## ch17.e3: the depth layout
#
# The depth transformer sees frame by frame: a big model reads frames over time and gives one
# vector per frame, and a small model writes that frame's K codes one by one. Every code then sees
# all coarser codes of its own frame, which the delay pattern only approximates. The price is K
# small steps per frame. Bonus 01 builds the model.

# %%
def flatten_frames(codes):
    """(K, T) codes -> (T * K,) in frame order: frame 0's K codes, then frame 1's, ..."""
    return codes.T.reshape(-1)


def unflatten_frames(sequence, n_codebooks):
    """The inverse of flatten_frames."""
    return sequence.reshape(-1, n_codebooks).T

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(draw_delay, (speak_at, with_rate), (flatten_frames, unflatten_frames))
