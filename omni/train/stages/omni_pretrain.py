# GENERATED from chapters/ch20_omni/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch20_omni (see its README for the explanation)."""

from omni.core.device import DEVICE
from omni.omni_model.balance import train_omni


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Stage S3: joint omni pretraining on the balanced mixture in data.mixture."""
    return train_omni(cfg, resume=resume, hooks=hooks, device=device)[3]
