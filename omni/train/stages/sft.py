# GENERATED from chapters/ch11_sft_lora/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch11_sft_lora (see its README for the explanation)."""

from omni.core.device import DEVICE
from omni.train.sft import train_sft


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Fine-tune train.init_from on the conversations in data.path."""
    return train_sft(cfg, resume=resume, hooks=hooks, device=device)[3]
