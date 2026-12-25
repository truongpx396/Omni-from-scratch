"""`omni chat` with --image and --audio, and with Chapter 06's model (tiny checkpoints)."""

from pathlib import Path

from omni.cli import main as cli

ROOT = Path(__file__).resolve().parents[2]
TINY = ["train.max_steps=2", "eval.iters=1", "eval.every_steps=2", "train.batch_size=2"]


def train(tmp_path, stage, config, name, *extra):
    """Train a tiny checkpoint with a stage; return its folder."""
    args = [
        "train",
        stage,
        "--config",
        str(ROOT / config),
        f"run.out_dir={tmp_path}",
        f"run.name={name}",
        *TINY,
        *extra,
    ]
    assert cli.main(args) == 0
    return tmp_path / name / "checkpoints" / "last"


def test_chat_answers_about_an_image(tmp_path, capsys):
    ckpt = train(tmp_path, "vlm-sft", "chapters/ch13_vision/configs/smoke.toml", "vlm")
    image = ROOT / "data/samples/images/000.png"
    code = cli.main(
        [
            "chat",
            "--ckpt",
            str(ckpt),
            "--image",
            str(image),
            "--prompt",
            "how many shapes are there?",
            "--max-tokens",
            "3",
        ]
    )
    assert code == 0 and capsys.readouterr().out.strip() is not None


def test_chat_transcribes_a_recording(tmp_path):
    ckpt = train(
        tmp_path,
        "speech-in-sft",
        "chapters/ch14_audio/configs/smoke.toml",
        "slm",
        "audio.width=32",
        "audio.layers=1",
        "audio.heads=2",
    )
    wav = next((ROOT / "data/samples/audio").glob("*.wav"))
    assert (
        cli.main(
            [
                "chat",
                "--ckpt",
                str(ckpt),
                "--audio",
                str(wav),
                "--prompt",
                "transcribe:",
                "--max-tokens",
                "3",
            ]
        )
        == 0
    )


def test_chat_refuses_media_the_model_cannot_read(tmp_path, capsys):
    ckpt = train(tmp_path, "vlm-sft", "chapters/ch13_vision/configs/smoke.toml", "vlm2")
    wav = next((ROOT / "data/samples/audio").glob("*.wav"))
    assert cli.main(["chat", "--ckpt", str(ckpt), "--audio", str(wav), "--prompt", "x"]) == 2
    assert "image model" in capsys.readouterr().err


def test_chat_loads_chapter_06_models(tmp_path):
    ckpt = train(
        tmp_path,
        "pretrain-modern",
        "chapters/ch06_modern_arch/configs/smoke.toml",
        "modern",
        "data.max_bytes=20000",
        "model.vocab_size=300",
    )
    assert cli.main(["chat", "--ckpt", str(ckpt), "--prompt", "The", "--max-tokens", "3"]) == 0


def test_chat_explains_a_pending_artifact(capsys):
    assert cli.main(["chat", "--ckpt", "artifact:ch14/speech-in", "--prompt", "x"]) != 0
    assert "not published yet" in capsys.readouterr().err
