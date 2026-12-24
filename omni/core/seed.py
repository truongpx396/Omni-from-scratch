"""Seed every random number generator, so runs repeat exactly.

Caveats about determinism:
- The same seed gives the same result on the same hardware class and software versions.
- Some GPU kernels are not deterministic. `deterministic=True` asks PyTorch to use deterministic
  versions where they exist and warns (instead of failing) where they do not.
- Results can still differ slightly between CPU, CUDA and MPS, or between PyTorch versions.
  That is why reference results are reported as ranges.
"""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all GPUs)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS generators
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
