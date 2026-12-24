"""Tests for the `omni` command-line tool (task T018)."""

import pytest
import torch

from omni.cli import main as cli
from omni.core.config import load_config
from omni.core.errors import CheckError, ConfigError, ResourceError

CONTRACT_COMMANDS = [
    "doctor",
    "fetch",
    "data",
    "tok-train",
    "train",
    "eval",
    "bench",
    "chat",
    "serve",
    "quantize",
    "plan",
    "speedrun",
    "submit",
]


def test_help_lists_every_subcommand(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for name in CONTRACT_COMMANDS:
        assert name in out


def test_doctor_exits_zero(capsys):
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "PyTorch" in out
    assert "Recommended track" in out


def test_unimplemented_command_names_its_chapter(capsys):
    assert cli.main(["serve"]) == 2
    assert "Chapter 23" in capsys.readouterr().err


@pytest.mark.parametrize(
    "error, code",
    [
        (RuntimeError("boom"), 1),
        (ConfigError("bad key"), 2),
        (CheckError("drift"), 3),
        (ResourceError("no memory"), 4),
        (torch.OutOfMemoryError("CUDA out of memory"), 4),
    ],
)
def test_exit_codes(error, code, capsys):
    def handler(_args):
        raise error

    assert cli.run_handler(handler, None) == code
    err = capsys.readouterr().err
    if code == 4:
        assert "gradient checkpointing" in err  # the ordered memory-saving checklist


def test_ok_handler_returns_zero():
    assert cli.run_handler(lambda _args: 0, None) == 0


def test_banner_prints_hardware_config_seed_estimate(tmp_path, capsys):
    path = tmp_path / "c.toml"
    path.write_text(
        "[run]\nseed = 5\n[train]\nmax_steps = 10\nbatch_tokens = 1024\n", encoding="utf-8"
    )
    cli.print_banner(load_config(path), path)
    out = capsys.readouterr().out
    for word in ("hardware", str(path), "seed", "5", "estimate"):
        assert word in out


def test_train_unknown_stage_lists_available(tmp_path, capsys):
    path = tmp_path / "c.toml"
    path.write_text("[run]\nseed = 1\n", encoding="utf-8")
    assert cli.main(["train", "warp-drive", "--config", str(path)]) == 2
    err = capsys.readouterr().err
    assert "pretrain        available" in err and "Chapter 11" in err


def test_train_bad_override_is_usage_error(tmp_path, capsys):
    path = tmp_path / "c.toml"
    path.write_text("[run]\nseed = 1\n", encoding="utf-8")
    assert cli.main(["train", "pretrain", "--config", str(path), "optim.lr=fast"]) == 2
    assert "optim.lr" in capsys.readouterr().err


def test_train_runs_a_registered_stage(tmp_path, monkeypatch, capsys):
    from omni.train import stages

    calls = {}

    class FakeStage:
        @staticmethod
        def run(config, resume=None):
            calls["seed"], calls["resume"] = config.run.seed, resume

    monkeypatch.setattr(stages, "load_stage", lambda name: FakeStage)
    path = tmp_path / "c.toml"
    path.write_text("[run]\nseed = 9\n", encoding="utf-8")
    assert cli.main(["train", "pretrain", "--config", str(path), "--resume", "ckpt"]) == 0
    assert calls == {"seed": 9, "resume": "ckpt"}
