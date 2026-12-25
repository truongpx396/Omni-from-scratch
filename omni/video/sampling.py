# GENERATED from chapters/ch15_video/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch15_video (see its README for the explanation)."""

import math


def sample_times(duration, fps, max_frames):
    """Sample times in seconds: fps per second, spread evenly if that would exceed max_frames."""
    count = max(1, min(max_frames, math.floor(duration * fps + 1e-9)))
    return [round(i * duration / count, 6) for i in range(count)]


def sample_frames(frames, fps, target_fps, max_frames):
    """(sampled frames, their times): the frame on screen at each sample time."""
    times = sample_times(len(frames) / fps, target_fps, max_frames)
    index = [min(len(frames) - 1, int(t * fps + 1e-6)) for t in times]
    return frames[index], times


def tokens_per_minute(fps, tokens_per_frame, audio_tokens_per_second=0.0):
    """Tokens one minute of video costs: frames times tokens per frame, plus sound."""
    return round(60 * (fps * tokens_per_frame + audio_tokens_per_second))
