# GENERATED from chapters/ch15_video/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch15_video (see its README for the explanation)."""

from omni.core.device import DEVICE
from omni.video.avlm import train_av


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Audio-visual tuning: answer questions about short clips with sound."""
    return train_av(cfg, resume, hooks, device)[3]
