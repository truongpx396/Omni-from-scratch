# GENERATED from chapters/ch12_pref_rl/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch12_pref_rl (see its README for the explanation)."""

from omni.train.dpo import train_dpo


def run(cfg, resume=None, hooks=None, device="cpu"):
    """DPO on on-policy pairs from the task in data.path; the policy lands in checkpoints/policy."""
    return train_dpo(cfg, resume=resume, hooks=hooks, device=device)[3]
