# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 18 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the conversation tools from the chapter.

# %%
import numpy as np

from omni.audio.vad import EnergyVAD  # noqa: F401
from omni.data.multimodal.audio_text import COMMANDS
from omni.data.multimodal.synth_duplex import NO_WORD, make_dialogue
from omni.data.multimodal.synth_speech import speak

# %% [markdown]
# ## Exercise ch18.e1 (warm-up): tune the detector for a noisy room
#
# Background noise can trigger the detector. Try `EnergyVAD(start_db=level, stop_db=level - 10)`
# for each level in `candidates`. Return the **lowest** level that finds exactly `expected` speech
# segments in `wave`. Each segment must be at least 0.5 s shorter than the recording; otherwise the
# noise merged everything into one long "speech" segment.

# %%
def tune_start_db(wave, candidates, expected=1):
    """The lowest start level among candidates that finds exactly `expected` segments."""
    raise NotImplementedError("TODO: try candidates from low to high")

# %% [markdown]
# ## Exercise ch18.e2 (core): backchannels
#
# Listeners say "mm-hm" while the other person talks; it shows they follow. Add backchannel tokens
# to a dialogue's text stream. Put `token` at frames where the user is audible and the model is
# silent. Use at most one every `every` frames, and only after the user has spoken for `after`
# frames in a row. Return the new text list; the original stays unchanged.

# %%
def add_backchannels(dialogue, token=NO_WORD + 1, every=8, after=4, hop=1280):
    """A copy of dialogue["text"] with backchannel tokens while the user speaks."""
    raise NotImplementedError("TODO: per frame, is the user audible (> 0.05) and the model silent?")

# %% [markdown]
# ## Exercise ch18.e3 (stretch): predict the end of a turn
#
# The half-duplex machine waits for 200 ms of silence before it answers. If the assistant knows the
# user's letters as they come (from a streaming recognizer), it can answer the moment a command is
# complete. Return True when `letters` spell a command and no longer command starts with them.

# %%
def turn_complete(letters):
    """True if letters spell a command that no longer command begins with."""
    raise NotImplementedError("TODO: compare with COMMANDS, and their prefixes")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        word = np.concatenate([np.zeros(8000), speak("stop"), np.zeros(8000)]).astype(np.float32)
        noisy = word + np.random.default_rng(0).normal(0, 0.03, len(word)).astype(np.float32)
        levels = list(range(-50, -9, 5))
        results["e1"] = e1(word, levels) == -50 and -30 <= e1(noisy, levels) <= -15
    except NotImplementedError:
        results["e1"] = None
    try:
        d = make_dialogue(4)
        text = e2(d)
        hop = 1280
        marks = [i for i, (a, b) in enumerate(zip(d["text"], text, strict=True)) if a != b]
        user_on = [np.abs(d["user"][i * hop:(i + 1) * hop]).max() > 0.05 for i in range(75)]
        results["e2"] = (bool(marks) and all(user_on[i] for i in marks)
                         and all(b - a >= 8 for a, b in zip(marks, marks[1:], strict=False))
                         and text is not d["text"])
    except NotImplementedError:
        results["e2"] = None
    try:
        results["e3"] = (not e3("sto") and e3("stop") and not e3("o") and not e3("of")
                         and e3("off") and e3("on") and e3("no") and not e3("x")
                         and all(e3(w) for w in COMMANDS))
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(tune_start_db, add_backchannels, turn_complete)
