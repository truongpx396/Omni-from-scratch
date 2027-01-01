# GENERATED from chapters/ch21_omni_posttrain/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch21_omni_posttrain (see its README for the explanation)."""

from omni.core.device import DEVICE
from omni.omni_model.posttrain import train_omni_sft


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Stage S4: omni instruction tuning from train.init_from on data.mixture."""
    return train_omni_sft(cfg, resume=resume, hooks=hooks, device=device)[2]
