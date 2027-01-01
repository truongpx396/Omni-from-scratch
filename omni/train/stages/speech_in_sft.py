# GENERATED from chapters/ch14_audio/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch14_audio (see its README for the explanation)."""

from omni.audio.speech_lm import train_speech_lm
from omni.core.device import DEVICE


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Speech in, text out: the audio connector and the language model learn to transcribe."""
    return train_speech_lm(cfg, resume, hooks, device)[3]
