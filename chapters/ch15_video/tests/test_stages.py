"""The av-sft stage runs through `omni train` and saves a usable checkpoint."""

from pathlib import Path

from omni.cli import main as cli

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke.toml"


def test_av_sft_stage_runs(tmp_path):
    args = ["train", "av-sft", "--config", str(SMOKE), f"run.out_dir={tmp_path}", "run.name=av",
            "train.max_steps=2", "eval.iters=1", "eval.every_steps=2", "train.batch_size=2"]
    assert cli.main(args) == 0
    last = tmp_path / "av" / "checkpoints" / "last"
    assert (last / "model.safetensors").exists() and (last / "tokenizer.json").exists()
