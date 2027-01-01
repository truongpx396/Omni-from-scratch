# GENERATED from chapters/ch11_sft_lora/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch11_sft_lora (see its README for the explanation)."""

from omni.core.device import DEVICE
from omni.train.lora import train_lora


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a LoRA adapter on train.init_from; the merged model lands in checkpoints/merged."""
    return train_lora(cfg, resume=resume, hooks=hooks, device=device)[3]
