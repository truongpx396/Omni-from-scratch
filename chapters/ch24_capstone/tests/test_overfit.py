"""Overfit test for Chapter 24: stages S0 and S1 of the speedrun memorize a tiny repeated text."""

from pathlib import Path

from omni.speedrun.stages import s0_tokenizer, s1_text

ROOT = Path(__file__).resolve().parents[3]


def test_tokenizer_and_text_stages_memorize_a_tiny_text(tmp_path):
    text = tmp_path / "tiny.txt"
    text.write_text("the cat sat on the mat and the dog ran to the sun. " * 300, encoding="utf-8")
    shared = ["model.arch=gpt_modern", "model.d_model=64", "model.n_layers=2", "model.n_heads=4",
              "model.pos=rope", "run.seed=0"]
    s0 = {"root": "/", "text": str(text).lstrip("/"), "text_bytes": 20_000, "vocab_size": 400}
    outputs = {"S0": s0_tokenizer(tmp_path, s0, {}, shared, 1.0)[0]}
    s1 = {"root": str(ROOT), "config": "chapters/ch06_modern_arch/configs/smoke.toml",
          "overrides": [f"data.path={text}", "data.max_bytes=20000", "data.seq_len=32",
                        "train.max_steps=200", "train.batch_size=8", "eval.every_steps=200",
                        "eval.iters=1"]}
    path, loss = s1_text(tmp_path, s1, outputs, shared, 1.0)
    assert (Path(path) / "model.safetensors").exists() and loss < 1.0
