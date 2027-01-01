# GENERATED from chapters/ch14_audio/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch14_audio (see its README for the explanation)."""

from omni.audio.asr import train_asr
from omni.core.device import DEVICE


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Speech recognition from scratch: an audio encoder and a character head, trained with CTC."""
    return train_asr(cfg, resume, hooks, device)[2]
