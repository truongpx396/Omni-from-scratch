# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch08_efficiency (see its README for the explanation)."""

import contextlib
import functools

import torch

from omni.core.errors import ConfigError


def autocast_factory(dtype="fp32", device_type="cpu"):
    """Return a function with no arguments that opens the autocast context for `dtype`."""
    if dtype == "fp32":
        return contextlib.nullcontext
    if dtype == "bf16":
        return functools.partial(torch.autocast, device_type=device_type, dtype=torch.bfloat16)
    raise ConfigError(f"precision.dtype = {dtype!r} is not supported by the training loop: "
                      "use fp32 or bf16. fp16 needs a loss scaler; fp8 needs special kernels "
                      "(bonus 02).")


def fast_bf16(device):
    """True where bf16 math is fast: CUDA GPUs of compute capability 8.0 (Ampere) or newer."""
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
