# GENERATED from chapters/ch17_speech_out/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch17_speech_out (see its README for the explanation)."""

from omni.audio.talker import train_talker
from omni.core.device import DEVICE


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a Talker that speaks the frozen Thinker's answers in codec frames."""
    return train_talker(cfg, resume=resume, hooks=hooks, device=device)[4]
