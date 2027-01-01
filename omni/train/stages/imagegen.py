# GENERATED from chapters/ch19_imagegen/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch19_imagegen (see its README for the explanation)."""

from omni.core.device import DEVICE
from omni.imagegen.flow_head import train_imagegen


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a caption-to-image model (VAE + backbone + flow head) from a config."""
    return train_imagegen(cfg, resume=resume, hooks=hooks, device=device)[2]
