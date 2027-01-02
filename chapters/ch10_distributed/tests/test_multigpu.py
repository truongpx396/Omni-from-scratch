"""Multi-GPU check for Chapter 10: 2-GPU data parallel and FSDP reach >= 1.8x one GPU's throughput."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
# Throughput only, so the bundled 5 MB sample is enough: no download needed.
STEPS = ["train.max_steps=200", "eval.every_steps=1000",
         "data.path=data/samples/text/fineweb_edu_sample.txt"]
# The full config is sized for 24 GB GPUs; on smaller ones (Kaggle's 16 GB T4s) use fp16 and
# smaller batches. The comparison stays fair: both sides use the same settings.
SMALL_GPU = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 20e9
FIT = ["precision.dtype=auto", "train.batch_size=16"] if SMALL_GPU else []


def run(command):
    """Run a training command from the repository root (it must succeed)."""
    subprocess.run(command, check=True, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"})


def steady_seconds(run_dir, start=50, end=200):
    """Training time from step `start` to step `end`: no start-up, no first-step warm-up."""
    times = {}
    for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        times[row["step"]] = row["time_s"]
    return times[end] - times[start]


@pytest.mark.multigpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_two_gpus_are_at_least_1_8_times_faster(strategy, tmp_path):
    out = [f"run.out_dir={tmp_path}", *STEPS, *FIT]
    run([sys.executable, "-m", "omni.cli.main", "train", "pretrain", "--config",
         str(CONFIGS / "full.toml"), "parallel.strategy=single", *out])
    run(["torchrun", "--nproc-per-node", "2", "-m", "omni.cli.main", "train", "pretrain",
         "--config", str(CONFIGS / f"{strategy}.toml"), *out])
    one = steady_seconds(tmp_path / "ch10-full")
    two = steady_seconds(tmp_path / f"ch10-{strategy}")  # rank 0's log
    assert 2 * one / two >= 1.8  # each rank processes a full batch: twice the work in time `two`


def test_steady_seconds_reads_the_last_run_in_the_log(tmp_path):
    """A rerun appends to log.jsonl; the timing comes from the last run's steps."""
    rows = [{"step": s, "time_s": s * 0.5} for s in (50, 200)]
    rows += [{"step": s, "time_s": s * 0.3} for s in (50, 200)]
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    assert steady_seconds(tmp_path) == pytest.approx(150 * 0.3)
