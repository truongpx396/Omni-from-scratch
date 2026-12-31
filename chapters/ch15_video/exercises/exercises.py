# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 15 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the video tools from the chapter.

# %%
import numpy as np

from omni.data.multimodal.image_text import NUMBERS  # noqa: F401
from omni.data.multimodal.video_text import make_clip
from omni.video.sampling import sample_times  # noqa: F401
from omni.vision.patch import visual_tokens  # noqa: F401

# %% [markdown]
# ## Exercise ch15.e1 (warm-up): what does a video cost?
#
# Return the tokens for `minutes` of video: frames at `fps` (but no more than `max_frames` in
# total), each costing `visual_tokens(image_size, patch, merge)`, plus `audio_rate` sound tokens
# per second.

# %%
def video_cost(minutes, fps=2, max_frames=10**9, image_size=224, patch=16, merge=2,
               audio_rate=12.5):
    """Total tokens for a video: sampled frames times tokens per frame, plus sound."""
    raise NotImplementedError("TODO: count frames with sample_times, then add sound tokens")

# %% [markdown]
# ## Exercise ch15.e2 (core): sample where things change
#
# Fixed-rate sampling wastes frames on still scenes and misses quick changes. Keep the first frame,
# then keep a frame only when it differs from the last kept frame by more than `threshold` (mean
# absolute difference of pixel values, 0 to 255). Return the kept times in seconds, at most
# `max_frames` of them.

# %%
def changed_frames(frames, fps, threshold=1.0, max_frames=32):
    """Times (s) of frames that differ enough from the last kept frame; the first always."""
    raise NotImplementedError("TODO: compare each frame with the last one you kept")

# %% [markdown]
# ## Exercise ch15.e3 (stretch): ask *when*
#
# Add a question type about timing: "in which second did the high beep sound?" The answer is the
# number of whole seconds before the beep, as a word ("zero", "one", ...). Return the question as a
# {"q", "a"} dict for one clip.

# %%
def when_question(clip, pitch="high"):
    """{"q": ..., "a": ...} asking in which second the beep of this pitch sounded."""
    raise NotImplementedError("TODO: read the beep time from clip['events']")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        results["e1"] = (e1(1) == 60 * 2 * 49 + 750 and e1(10, max_frames=32) == 32 * 49 + 7500
                         and e1(1, audio_rate=0) == 5880)
    except NotImplementedError:
        results["e1"] = None
    try:
        ok = True
        for seed in range(10):
            clip = make_clip(seed)
            colors = clip["events"]["colors"]
            changes = [0.0] + [float(s) for s in range(1, 4) if colors[s] != colors[s - 1]]
            ok &= e2(clip["frames"], clip["fps"]) == changes
        still = np.zeros((40, 8, 8, 3), np.uint8)
        results["e2"] = ok and e2(still, 10) == [0.0]
    except NotImplementedError:
        results["e2"] = None
    try:
        ok = True
        for seed in range(10):
            clip = make_clip(seed)
            beep = [b for b in clip["events"]["beeps"] if b["pitch"] == "low"][0]
            qa = e3(clip, "low")
            words = ["zero", "one", "two", "three"]
            ok &= "low beep" in qa["q"] and qa["a"] == words[int(beep["time"])]
        results["e3"] = ok
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(video_cost, changed_frames, when_question)
