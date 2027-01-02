# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch08_efficiency (see its README for the explanation)."""

import contextlib
import functools

import torch

from omni.core.errors import ConfigError
from omni.train.loop import NoScaler

HALF = {"bf16": torch.bfloat16, "fp16": torch.float16}


def autocast_factory(dtype="fp32", device_type="cpu"):
    """Return a function with no arguments that opens the autocast context for `dtype`."""
    if dtype == "fp32":
        return contextlib.nullcontext
    if dtype in HALF:
        return functools.partial(torch.autocast, device_type=device_type, dtype=HALF[dtype])
    raise ConfigError(f"precision.dtype = {dtype!r} is not supported by the training loop: "
                      "use fp32, bf16, fp16 or auto. fp8 needs special kernels (bonus 02).")


def make_scaler(dtype, device_type="cpu"):
    """torch's GradScaler for fp16, whose small range turns tiny gradients into zeros; else none."""
    return torch.amp.GradScaler(device_type) if dtype == "fp16" else NoScaler()


def resolve_dtype(dtype, device):
    """precision.dtype "auto": bf16 where it is fast, fp16 on other CUDA GPUs, fp32 elsewhere."""
    if dtype != "auto":
        return dtype
    if fast_bf16(device):
        return "bf16"
    return "fp16" if torch.device(device).type == "cuda" else "fp32"


def fast_bf16(device):
    """True where bf16 math is fast: CUDA GPUs of compute capability 8.0 (Ampere) or newer."""
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
