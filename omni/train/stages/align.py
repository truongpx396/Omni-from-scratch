# GENERATED from chapters/ch13_vision/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch13_vision (see its README for the explanation)."""

from omni.core.device import DEVICE
from omni.vision.vlm import train_vlm


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Alignment: encoder and language model frozen; the projector learns from captions."""
    cfg.train.freeze = sorted(set(cfg.train.freeze) | {"lm", "vision.encoder"})
    return train_vlm(cfg, "caption", resume, hooks, device)[2]
