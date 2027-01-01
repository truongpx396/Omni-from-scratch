# GENERATED from chapters/ch18_duplex/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch18_duplex (see its README for the explanation)."""

from omni.audio.duplex import train_duplex
from omni.audio.talker import load_codec
from omni.core.device import DEVICE


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Full duplex: one model listens and speaks at once, and yields when interrupted."""
    return train_duplex(cfg, load_codec(cfg.talker.codec, cfg), resume, hooks, device)[2]
