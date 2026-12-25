"""The talker stage trains through `omni train`, and `omni chat --speak` speaks its answers."""

from pathlib import Path

from omni.cli import main as cli

ROOT = Path(__file__).resolve().parents[3]
TINY = ["train.max_steps=2", "eval.iters=1", "eval.every_steps=2", "train.batch_size=2"]


def test_talker_stage_and_chat_speak(tmp_path, capsys):
    codec_cfg = ROOT / "chapters/ch16_tokenizers_vq_codec/configs/smoke.toml"
    assert cli.main(["train", "codec", "--config", str(codec_cfg), f"run.out_dir={tmp_path}",
                     "run.name=codec", "codec.width=8", "codec.dim=16", *TINY]) == 0
    talker_cfg = ROOT / "chapters/ch17_speech_out/configs/smoke.toml"
    codec_dir = tmp_path / "codec" / "checkpoints" / "last"
    assert cli.main(["train", "talker", "--config", str(talker_cfg), f"run.out_dir={tmp_path}",
                     "run.name=talker", f"talker.codec=scratch:{codec_dir}", *TINY]) == 0
    ckpt = tmp_path / "talker" / "checkpoints" / "last"
    out = tmp_path / "chat"
    assert cli.main(["chat", "--ckpt", str(ckpt), "--speak", "--prompt", "stop",
                     "--max-tokens", "2", "--out-dir", str(out)]) == 0
    assert "first_audio_ms=" in capsys.readouterr().out and (out / "answer_1.wav").exists()
