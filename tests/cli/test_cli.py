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


def test_unimplemented_command_names_its_chapter(capsys, monkeypatch):
    commands = {**cli.COMMANDS, "teleport": ("teleport_not_written", "99", "a future command")}
    monkeypatch.setattr(cli, "COMMANDS", commands)
    assert cli.main(["teleport"]) == 2
    assert "Chapter 99" in capsys.readouterr().err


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
    assert "pretrain        available" in err and "omni-sft        available" in err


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


def test_bench_single_technique_runs_baseline_and_technique(tmp_path, capsys):
    """`omni bench fused-adamw` prints a two-row table on a tiny config."""
    from pathlib import Path

    from omni.cli import main as cli_main

    smoke = Path(__file__).resolve().parents[2] / "chapters/ch08_efficiency/configs/smoke.toml"
    code = cli_main.main(
        [
            "bench",
            "fused-adamw",
            "--config",
            str(smoke),
            "--steps",
            "3",
            "--device",
            "cpu",
            f"run.out_dir={tmp_path}",
            "data.max_bytes=200000",
            "model.vocab_size=300",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "| baseline |" in out and "| + fused AdamW |" in out and "1.00x" in out


def test_train_passes_hooks_and_device_to_stages_that_accept_them():
    from pathlib import Path

    from omni.cli.train import stage_extras
    from omni.core.config import load_config
    from omni.train import stages
    from omni.train.loop import TrainHooks

    smoke = Path(__file__).resolve().parents[2] / "chapters/ch08_efficiency/configs/smoke.toml"
    extras = stage_extras(stages.load_stage("pretrain"), load_config(smoke))
    assert isinstance(extras["hooks"], TrainHooks) and extras["device"] in {"cpu", "cuda"}


def test_plan_turns_hours_into_a_model_size(capsys):
    from omni.cli import main as cli_main

    assert cli_main.main(["plan", "--gpu", "rtx4090-24gb", "--hours", "3"]) == 0
    out = capsys.readouterr().out
    assert "72M parameters" in out and "1.44B tokens" in out and "$1.20" in out


def test_plan_rejects_a_dollar_budget_on_a_free_device(capsys):
    from omni.cli import main as cli_main

    assert cli_main.main(["plan", "--gpu", "laptop-cpu", "--usd", "5"]) == 2
    assert "no hourly price" in capsys.readouterr().err


def test_bench_rerun_skips_rows_it_already_measured(tmp_path, capsys, monkeypatch):
    """A second `omni bench` with the same settings reads the saved rows instead of training."""
    from pathlib import Path

    from omni.bench import harness
    from omni.cli import main as cli_main

    smoke = Path(__file__).resolve().parents[2] / "chapters/ch08_efficiency/configs/smoke.toml"
    args = [
        "bench",
        "fused-adamw",
        "--config",
        str(smoke),
        "--steps",
        "3",
        "--device",
        "cpu",
        f"run.out_dir={tmp_path}",
        "data.max_bytes=200000",
        "model.vocab_size=300",
    ]
    assert cli_main.main(args) == 0
    first = capsys.readouterr().out

    def no_training(*a, **k):
        """Fail if the benchmark trains again."""
        raise AssertionError("a saved row was measured again")

    monkeypatch.setattr(harness, "bench_config", no_training)
    assert cli_main.main(args) == 0
    assert capsys.readouterr().out == first
    assert (tmp_path / "ch08-smoke" / "bench-fused-adamw.jsonl").exists()
