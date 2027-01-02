# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch08_efficiency (see its README for the explanation)."""

import torch

from omni.core.device import DEVICE, capabilities
from omni.train.loop import TrainHooks
from omni.train.optim.build import build_optimizer
from omni.train.precision import autocast_factory, make_scaler, resolve_dtype


def hooks_from_config(cfg, device=DEVICE):
    """TrainHooks for Chapter 05's loop, built from precision.*, optim.* and train.*."""
    device = torch.device(device)

    def wrap_model(model):
        """Switch on gradient checkpointing when asked and the model supports it."""
        if cfg.train.grad_checkpointing and hasattr(model, "gradient_checkpointing"):
            model.gradient_checkpointing = True
        return model

    def compile_model(model):
        """Compile in place, so parameter names stay the same, when asked and supported."""
        if cfg.precision.compile and capabilities(device).compile_supported:
            model.compile()
        return model

    dtype = resolve_dtype(cfg.precision.dtype, device)  # "auto" -> bf16, fp16 or fp32 here
    return TrainHooks(wrap_model=wrap_model, build_optimizer=build_optimizer,
                      autocast=autocast_factory(dtype, device.type),
                      scaler=make_scaler(dtype, device.type), compile_model=compile_model)
