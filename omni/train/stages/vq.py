# GENERATED from chapters/ch16_tokenizers_vq_codec/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch16_tokenizers_vq_codec (see its README for the explanation)."""

from omni.core.device import DEVICE
from omni.tokenizers.vq import train_vq_image


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Train an image tokenizer (VQ-VAE) on shape scenes."""
    return train_vq_image(cfg, resume, hooks, device)[1]
