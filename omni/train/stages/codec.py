# GENERATED from chapters/ch16_tokenizers_vq_codec/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch16_tokenizers_vq_codec (see its README for the explanation)."""

from omni.tokenizers.codec_scratch import train_codec


def run(cfg, resume=None, hooks=None, device="cpu"):
    """Train a speech codec from scratch: convolutions, residual quantizer, spectral loss."""
    return train_codec(cfg, resume, hooks, device)[2]
