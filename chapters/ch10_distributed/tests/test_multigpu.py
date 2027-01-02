"""Multi-GPU check for Chapter 10: 2-GPU data parallel and FSDP reach >= 1.8x one GPU's throughput."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
# Throughput only, so the bundled 5 MB sample is enough: no download needed.
STEPS = ["train.max_steps=200", "eval.every_steps=1000",
         "data.path=data/samples/text/fineweb_edu_sample.txt"]


def timed(command):
    """Seconds a command takes (it must succeed)."""
    start = time.perf_counter()
    subprocess.run(command, check=True, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"})
    return time.perf_counter() - start


@pytest.mark.multigpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_two_gpus_are_at_least_1_8_times_faster(strategy, tmp_path):
    out = [f"run.out_dir={tmp_path}"]
    single = [sys.executable, "-m", "omni.cli.main", "train", "pretrain", "--config",
              str(CONFIGS / "full.toml"), "parallel.strategy=single", *STEPS, *out]
    timed(single)  # warm-up: prepares the tokenizer and data once
    one = timed(single)
    two = timed(["torchrun", "--nproc-per-node", "2", "-m", "omni.cli.main", "train", "pretrain",
                 "--config", str(CONFIGS / f"{strategy}.toml"), *STEPS, *out])
    assert 2 * one / two >= 1.8  # each rank processes a full batch: twice the work in time `two`
