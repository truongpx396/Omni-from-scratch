"""`omni doctor`: check Python, PyTorch, accelerator, memory and disk; recommend a track."""

import os
import platform
import shutil
import sys
import tomllib
from pathlib import Path

import torch

TRACKS_PATH = Path(__file__).resolve().parents[2] / "curriculum" / "tracks.toml"


def add_arguments(parser) -> None:
    """`omni doctor` takes no arguments."""


def run(_args) -> int:
    """Print a short health report and the recommended learning track."""
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_mem = [torch.cuda.get_device_properties(i).total_memory / 1e9 for i in range(gpu_count)]
    accel = "CUDA" if gpu_count else ("MPS" if torch.backends.mps.is_available() else "CPU only")
    print(f"Python      : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"PyTorch     : {torch.__version__}")
    print(f"Accelerator : {accel}")
    for i, mem in enumerate(gpu_mem):
        print(f"  GPU {i}     : {torch.cuda.get_device_name(i)}, {mem:.0f} GB")
    ram = total_ram_gb()
    print(f"RAM         : {ram:.0f} GB" if ram else "RAM         : unknown")
    print(f"Free disk   : {shutil.disk_usage(Path.cwd()).free / 1e9:.0f} GB")
    track = recommend_track(gpu_mem)
    print(f"Recommended track: {track['title']} ({track['hardware']})")
    return 0


def recommend_track(gpu_memory_gb: list[float]) -> dict:
    """Pick laptop / single_gpu / scale_up from the GPUs that are present."""
    with open(TRACKS_PATH, "rb") as f:
        tracks = {t["id"]: t for t in tomllib.load(f)["track"]}
    big = [m for m in gpu_memory_gb if m >= 20]
    if len(big) >= 2:
        return tracks["scale_up"]
    if big:
        return tracks["single_gpu"]
    return tracks["laptop"]


def total_ram_gb() -> float | None:
    """Total physical memory in GB, without extra dependencies."""
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        if platform.system() == "Windows":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                """Layout of the Windows MEMORYSTATUSEX struct."""

                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullTotalPhys / 1e9
    except (OSError, ValueError, AttributeError):
        return None
    return None
