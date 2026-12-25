# GENERATED from chapters/ch09_scaling/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch09_scaling (see its README for the explanation)."""

from omni.core.errors import ConfigError
from omni.core.estimate import HARDWARE
from omni.scaling.laws import chinchilla_optimal


def shape_for_params(params, aspect=64, multiple=64):
    """(layers, width) for about `params` non-embedding parameters, with width ≈ aspect × layers."""
    layers = max(1, round((params / (12 * aspect**2)) ** (1 / 3)))
    d_model = max(multiple, round((params / (12 * layers)) ** 0.5 / multiple) * multiple)
    return layers, d_model


def plan(hardware="rtx4090-24gb", hours=None, usd=None, tokens_per_param=20.0, mfu=None):
    """Turn a budget (hours or US dollars) on one device into model size, tokens, time and cost."""
    if (hours is None) == (usd is None):
        raise ConfigError("give exactly one budget: hours or usd")
    hw = HARDWARE[hardware]
    if usd is not None:
        if not hw.usd_per_hour:
            raise ConfigError(f"{hardware} has no hourly price; give hours instead")
        hours = usd / hw.usd_per_hour
    compute = hw.peak_tflops * 1e12 * (mfu or hw.mfu) * hours * 3600
    params, tokens = chinchilla_optimal(compute, tokens_per_param)
    layers, d_model = shape_for_params(params)
    return {"hardware": hardware, "hours": hours, "cost_usd": hours * hw.usd_per_hour,
            "compute": compute, "params": params, "tokens": tokens, "n_layers": layers,
            "d_model": d_model, "memory_gb": 16 * params / 1e9}
