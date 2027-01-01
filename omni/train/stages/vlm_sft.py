# GENERATED from chapters/ch13_vision/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch13_vision (see its README for the explanation)."""

from omni.core.device import DEVICE
from omni.vision.vlm import train_vlm


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Instruction tuning: the projector and the language model learn to answer questions."""
    return train_vlm(cfg, "qa", resume, hooks, device)[2]
