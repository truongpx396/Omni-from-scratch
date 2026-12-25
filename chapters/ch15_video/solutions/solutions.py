# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 15 solutions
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

from omni.data.multimodal.image_text import NUMBERS  # noqa: E402
from omni.data.multimodal.video_text import make_clip  # noqa: E402
from omni.video.sampling import sample_times  # noqa: E402
from omni.vision.patch import visual_tokens  # noqa: E402

# %% [markdown]
# ## ch15.e1: the cost of a video
#
# One minute at 2 frames per second is 120 frames × 49 = 5,880 tokens, plus 750 for sound. Capping
# the frames keeps long videos affordable, but then frames are far apart: a 10-minute video with 32
# frames sees one frame every 19 seconds. Sound is not capped here, so it dominates long videos.

# %%
def video_cost(minutes, fps=2, max_frames=10**9, image_size=224, patch=16, merge=2,
               audio_rate=12.5):
    """Total tokens for a video: sampled frames times tokens per frame, plus sound."""
    frames = len(sample_times(minutes * 60, fps, max_frames))
    return frames * visual_tokens(image_size, patch, merge) + round(minutes * 60 * audio_rate)


print(video_cost(1), video_cost(10, max_frames=32), "tokens")

# %% [markdown]
# ## ch15.e2: sample where things change
#
# In our clips the picture changes only when the color does, so this keeps one frame per color: up
# to 4 frames instead of 8, and none of the changes is missed. Real videos need a smarter measure
# of change, such as differences between encoder features instead of raw pixels.

# %%
def changed_frames(frames, fps, threshold=1.0, max_frames=32):
    """Times (s) of frames that differ enough from the last kept frame; the first always."""
    kept, last = [0.0], frames[0].astype(np.float32)
    for i in range(1, len(frames)):
        frame = frames[i].astype(np.float32)
        if np.abs(frame - last).mean() > threshold and len(kept) < max_frames:
            kept.append(round(i / fps, 6))
            last = frame
    return kept


print(changed_frames(make_clip(0)["frames"], 8), make_clip(0)["events"]["colors"])

# %% [markdown]
# ## ch15.e3: asking when
#
# This question needs the time ids: the model must read the beep's time from its position, not
# from any color. Add it to `clip_questions` and train; accuracy on it shows whether the model uses
# time. Try training once with time-aligned positions and once with plain sequence positions.

# %%
def when_question(clip, pitch="high"):
    """{"q": ..., "a": ...} asking in which second the beep of this pitch sounded."""
    beep = next(b for b in clip["events"]["beeps"] if b["pitch"] == pitch)
    return {"q": f"in which second did the {pitch} beep sound?", "a": NUMBERS[int(beep["time"])]}


print(when_question(make_clip(0)))

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(video_cost, changed_frames, when_question)
