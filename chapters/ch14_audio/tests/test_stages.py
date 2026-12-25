"""The asr and speech-in-sft stages run through `omni train` and save usable checkpoints."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from omni.cli import main as cli

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke.toml"


def test_asr_then_speech_in_sft_with_the_frozen_encoder(tmp_path):
    tiny = [f"run.out_dir={tmp_path}", "train.max_steps=3", "eval.iters=1", "eval.every_steps=3",
            "train.batch_size=4", "audio.width=32", "audio.layers=1", "audio.heads=2"]
    assert cli.main(["train", "asr", "--config", str(SMOKE), "run.name=asr", *tiny]) == 0
    asr = tmp_path / "asr" / "checkpoints" / "last"
    assert cli.main(["train", "speech-in-sft", "--config", str(SMOKE), "run.name=slm", *tiny,
                     f"audio.encoder=scratch:{asr}", "audio.freeze_encoder=true"]) == 0
    slm = tmp_path / "slm" / "checkpoints" / "last"
    assert (slm / "tokenizer.json").exists()
    encoder = {k: v for k, v in load_file(str(asr / "model.safetensors")).items()
               if k.startswith("encoder.")}
    reloaded = load_file(str(slm / "model.safetensors"))
    for key, value in encoder.items():  # the frozen encoder is unchanged inside the new model
        assert torch.equal(reloaded["connectors.audio." + key], value)
