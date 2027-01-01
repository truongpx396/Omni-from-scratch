# GENERATED from chapters/ch12_pref_rl/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch12_pref_rl (see its README for the explanation)."""

from omni.core.device import DEVICE
from omni.train.grpo import train_grpo


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """GRPO against the task in data.path; the policy lands in checkpoints/policy."""
    return train_grpo(cfg, resume=resume, hooks=hooks, device=device)[3]
