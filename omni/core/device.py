"""Pick a device and describe what it can do.

`resolve_device("auto")` picks CUDA, then Apple's Metal Performance Shaders (MPS), then CPU.
`capabilities(device)` reports which speed features are safe to turn on.
`DEVICE` is where chapter code trains and runs unless told otherwise (see `training_device`).
"""

import os
import platform
import warnings
from dataclasses import dataclass

import torch


@dataclass
class Capabilities:
    """What the chosen device supports."""

    device: str
    name: str
    memory_gb: float | None
    bf16: bool
    fp8: bool
    compile_supported: bool
    flash_sdpa: bool


def training_device() -> str:
    """Where chapters train by default: a CUDA GPU when there is one, otherwise the CPU.

    Set the environment variable OMNI_DEVICE (cpu, cuda or mps) to choose. Apple's MPS is not picked
    on its own: results on a laptop then match the outputs recorded in each chapter's expected/.
    """
    return os.environ.get("OMNI_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


DEVICE = training_device()


def resolve_device(preference: str = "auto") -> torch.device:
    """Turn 'auto' | 'cpu' | 'cuda' | 'mps' into a torch.device that exists here."""
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda was requested, but no CUDA GPU is available")
    if preference == "mps" and not torch.backends.mps.is_available():
        raise ValueError("--device mps was requested, but MPS is not available")
    return torch.device(preference)


def capabilities(device: torch.device) -> Capabilities:
    """Report device name, memory, and which speed features are supported."""
    on_windows = platform.system() == "Windows"
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        major, _ = torch.cuda.get_device_capability(device)
        return Capabilities(
            device="cuda",
            name=props.name,
            memory_gb=round(props.total_memory / 1e9, 1),
            # Native bf16 needs Ampere (compute capability 8.0) or newer. Older GPUs such as the T4
            # (7.5) on free Colab and Kaggle only emulate it: it works, but slowly.
            bf16=major >= 8,
            fp8=major >= 9,  # Hopper (H100) and newer
            compile_supported=not on_windows,
            flash_sdpa=major >= 8,
        )
    if device.type == "mps":
        return Capabilities(
            "mps",
            "Apple GPU (MPS)",
            None,
            bf16=True,
            fp8=False,
            compile_supported=False,
            flash_sdpa=False,
        )
    return Capabilities(
        "cpu",
        platform.processor() or platform.machine(),
        None,
        bf16=True,
        fp8=False,
        compile_supported=not on_windows,
        flash_sdpa=False,
    )


def maybe_compile(model: torch.nn.Module, enabled: bool, device: torch.device) -> torch.nn.Module:
    """Compile the model when asked and supported; otherwise warn and run eagerly."""
    if not enabled:
        return model
    if not capabilities(device).compile_supported:
        warnings.warn("torch.compile is not supported here; running in eager mode", stacklevel=2)
        return model
    return torch.compile(model)


def describe_hardware(device: torch.device | None = None) -> str:
    """One line describing the hardware, for the startup banner."""
    device = device or resolve_device("auto")
    caps = capabilities(device)
    count = torch.cuda.device_count() if device.type == "cuda" else 0
    mem = f", {caps.memory_gb} GB" if caps.memory_gb else ""
    gpus = f"{count}× " if count > 1 else ""
    return f"{device.type}: {gpus}{caps.name}{mem} (PyTorch {torch.__version__})"
