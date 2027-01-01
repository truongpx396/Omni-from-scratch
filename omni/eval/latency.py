# GENERATED from chapters/ch22_eval/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch22_eval (see its README for the explanation)."""

import statistics
import sys
import time

import torch

from omni.core.device import DEVICE


def peak_memory_mb(device=DEVICE):
    """Peak memory so far: CUDA's allocator counter, or the process's peak resident size."""
    if str(device).startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 2**20
    try:
        import resource
    except ImportError:  # Windows has no resource module
        return float("nan")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, else KiB


@torch.no_grad()
def generation_latency(model, prompt_ids, new_tokens=32, runs=3):
    """{"first_token_ms", "tokens_per_s"}: medians over runs, after one warm-up run."""
    device = next(model.parameters()).device
    firsts, speeds = [], []
    for i in range(runs + 1):
        start, cache = time.perf_counter(), model.new_cache()
        logits, _ = model(torch.tensor([prompt_ids], device=device), cache=cache)
        token = logits[:, -1:].argmax(-1)
        first = time.perf_counter()
        for _ in range(new_tokens - 1):
            logits, _ = model(token, cache=cache)
            token = logits[:, -1:].argmax(-1)
        if i:  # skip the warm-up run
            firsts.append(first - start)
            speeds.append((new_tokens - 1) / (time.perf_counter() - first))
    return {"first_token_ms": 1000 * statistics.median(firsts),
            "tokens_per_s": statistics.median(speeds)}
