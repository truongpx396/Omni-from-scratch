"""A long run that stops halfway continues with `--resume auto` and ends where it would have."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from omni.cli import main as cli
from omni.core.config import load_config

SAMPLE = Path(__file__).resolve().parents[2] / "data/samples/text/fineweb_edu_sample.txt"


class Stop(Exception):
    """Raised by a hook to simulate a run that is killed halfway."""


def write_config(tmp_path: Path) -> Path:
    """A tiny pretrain config that saves a checkpoint every 10 steps."""
    path = tmp_path / "tiny.toml"
    path.write_text(
        f'[run]\nseed = 0\nout_dir = "{tmp_path.as_posix()}/runs"\n'
        f'[data]\npath = "{SAMPLE.as_posix()}"\nmax_bytes = 20000\nseq_len = 16\n'
        "val_fraction = 0.1\n"
        "[model]\nvocab_size = 300\nd_model = 32\nn_layers = 1\nn_heads = 4\n"
        "[train]\nmax_steps = 40\nbatch_size = 4\nsave_every = 10\n"
        "[optim]\nwarmup_steps = 5\n[eval]\nevery_steps = 1000\niters = 2\n"
        "[log]\nevery_steps = 1000\n",
        encoding="utf-8",
    )
    return path


def test_stopped_run_resumes_to_the_same_weights(tmp_path):
    from omni.train.hooks import hooks_from_config
    from omni.train.stages import pretrain

    config = write_config(tmp_path)
    assert cli.main(["train", "pretrain", "--config", str(config), "run.name=whole"]) == 0

    cfg = load_config(config, ["run.name=halves"])
    hooks = hooks_from_config(cfg)

    def stop_at_25(step, metrics):
        """Kill the run after step 25; the last checkpoint is from step 20."""
        if step + 1 == 25:
            raise Stop

    hooks.on_step = stop_at_25
    with pytest.raises(Stop):
        pretrain.run(cfg, hooks=hooks)
    runs = tmp_path / "runs"
    assert (runs / "halves" / "data" / "source.json").exists()  # finished data work is marked
    stamp = (runs / "halves" / "data" / "train.bin").stat().st_mtime_ns

    args = ["train", "pretrain", "--config", str(config), "run.name=halves", "--resume", "auto"]
    assert cli.main(args) == 0
    assert (runs / "halves" / "data" / "train.bin").stat().st_mtime_ns == stamp  # shards reused
    whole = load_file(str(runs / "whole" / "checkpoints" / "last" / "model.safetensors"))
    halves = load_file(str(runs / "halves" / "checkpoints" / "last" / "model.safetensors"))
    assert whole.keys() == halves.keys()
    assert all(torch.allclose(whole[k], halves[k], atol=1e-6) for k in whole)


def test_resume_auto_starts_fresh_when_there_is_no_checkpoint(tmp_path, capsys):
    from omni.cli.train import resolve_resume

    cfg = load_config(write_config(tmp_path), ["run.name=new"])
    assert resolve_resume("auto", cfg) is None
    assert "starting fresh" in capsys.readouterr().out
    assert resolve_resume("some/folder", cfg) == "some/folder"
