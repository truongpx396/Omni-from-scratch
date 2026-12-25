# GENERATED from chapters/ch15_video/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch15_video (see its README for the explanation)."""

from pathlib import Path

import numpy as np


def read_video(path):
    """(frames (T, H, W, 3) uint8, frames per second) from a .npz clip, or a video file via PyAV."""
    path = Path(path)
    if path.suffix == ".npz":
        data = np.load(path)
        return data["frames"], float(data["fps"])
    try:
        import av
    except ImportError:
        raise ImportError("reading video files needs PyAV: uv sync --group vision-io") from None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
        return np.stack(frames), float(stream.average_rate)
