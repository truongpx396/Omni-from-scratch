"""The vq and codec stages run through `omni train` and save checkpoints."""

from pathlib import Path

from omni.cli import main as cli

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TINY = ["train.max_steps=2", "eval.iters=1", "eval.every_steps=2", "train.batch_size=2"]


def test_vq_and_codec_stages_run(tmp_path):
    for stage, config in [("vq", "vq_smoke.toml"), ("codec", "smoke.toml")]:
        args = ["train", stage, "--config", str(CONFIGS / config), f"run.out_dir={tmp_path}",
                f"run.name={stage}", *TINY]
        assert cli.main(args) == 0
        assert (tmp_path / stage / "checkpoints" / "last" / "model.safetensors").exists()
