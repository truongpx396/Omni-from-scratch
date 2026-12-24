# GENERATED from chapters/ch05_pretraining/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch05_pretraining (see its README for the explanation)."""

import math


def lr_at(step, base_lr, warmup, max_steps, schedule="cosine", min_ratio=0.1, decay_frac=0.2):
    """Learning rate at `step`: linear warmup, then cosine, warmup-stable-decay, or constant."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    floor = base_lr * min_ratio
    if schedule == "constant":
        return base_lr
    if schedule == "wsd":
        decay_start = max_steps * (1 - decay_frac)
        if step < decay_start:
            return base_lr
        progress = min(1.0, (step - decay_start) / (max_steps - decay_start))
        return base_lr - (base_lr - floor) * progress
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return floor + (base_lr - floor) * 0.5 * (1 + math.cos(math.pi * progress))
