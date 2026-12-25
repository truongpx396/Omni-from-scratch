"""The duplex stage trains through `omni train` with a codec from Chapter 16's stage."""

from pathlib import Path

from omni.cli import main as cli

ROOT = Path(__file__).resolve().parents[3]
TINY = ["train.max_steps=2", "eval.iters=1", "eval.every_steps=2", "train.batch_size=2"]


def test_duplex_stage_runs(tmp_path):
    codec_cfg = ROOT / "chapters/ch16_tokenizers_vq_codec/configs/smoke.toml"
    assert cli.main(["train", "codec", "--config", str(codec_cfg), f"run.out_dir={tmp_path}",
                     "run.name=codec", "codec.width=8", "codec.dim=16", *TINY]) == 0
    codec_dir = tmp_path / "codec" / "checkpoints" / "last"
    cfg = ROOT / "chapters/ch18_duplex/configs/smoke.toml"
    assert cli.main(["train", "duplex", "--config", str(cfg), f"run.out_dir={tmp_path}",
                     "run.name=duplex", f"talker.codec=scratch:{codec_dir}", *TINY]) == 0
    assert (tmp_path / "duplex" / "checkpoints" / "last" / "model.safetensors").exists()
