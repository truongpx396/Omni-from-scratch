# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 18 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

from omni.audio.vad import EnergyVAD  # noqa: E402
from omni.data.multimodal.audio_text import COMMANDS  # noqa: E402
from omni.data.multimodal.synth_duplex import NO_WORD  # noqa: E402

# %% [markdown]
# ## ch18.e1: tuning for noise
#
# In the quiet recording even −50 dB works. With noise around −30 dB, low thresholds see speech
# everywhere and merge it into one long segment or split it into many. The lowest level that gives
# exactly one segment sits just above the noise. Real products measure the noise level as they run
# and set the threshold from it.

# %%
def tune_start_db(wave, candidates, expected=1):
    """The lowest start level among candidates that finds exactly `expected` segments."""
    for level in sorted(candidates):
        vad = EnergyVAD(start_db=level, stop_db=level - 10)
        segments = vad.segments(wave)
        if len(segments) == expected and segments[0][1] - segments[0][0] < len(wave) / 16000 - 0.5:
            return level
    return None

# %% [markdown]
# ## ch18.e2: backchannels
#
# The rule keeps backchannels sparse and only while the user really talks. Add the token to the
# word vocabulary and its sound to the model's track, and a duplex model learns to murmur while
# listening, something a turn-taking machine cannot express.

# %%
def add_backchannels(dialogue, token=NO_WORD + 1, every=8, after=4, hop=1280):
    """A copy of dialogue["text"] with backchannel tokens while the user speaks."""
    text, run, last = list(dialogue["text"]), 0, -every
    for i in range(len(text)):
        user_on = np.abs(dialogue["user"][i * hop:(i + 1) * hop]).max() > 0.05
        model_on = np.abs(dialogue["model"][i * hop:(i + 1) * hop]).max() > 0.05
        run = run + 1 if user_on else 0
        if user_on and not model_on and run >= after and i - last >= every:
            text[i], last = token, i
    return text

# %% [markdown]
# ## ch18.e3: end of turn
#
# "on" and "off" both start with "o", so "o" is not complete; "on" is, because no command starts with
# "on" and goes on. With this rule the assistant can answer the moment the word ends, saving the
# 200 ms hangover. Real systems learn an end-of-turn model from the words and the voice's melody.

# %%
def turn_complete(letters):
    """True if letters spell a command that no longer command begins with."""
    return letters in COMMANDS and not any(c != letters and c.startswith(letters) for c in COMMANDS)

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(tune_start_db, add_backchannels, turn_complete)
