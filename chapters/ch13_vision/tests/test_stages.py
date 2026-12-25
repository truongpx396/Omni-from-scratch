"""The align and vlm-sft stages run through `omni train`, save checkpoints, and freeze correctly."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from omni.cli import main as cli

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke.toml"


def test_vlm_sft_then_align_trains_only_the_projector(tmp_path):
    tiny = [f"run.out_dir={tmp_path}", "train.max_steps=4", "eval.iters=1", "eval.every_steps=4",
            "model.vocab_size=300", "train.batch_size=4"]
    assert cli.main(["train", "vlm-sft", "--config", str(SMOKE), "run.name=sft", *tiny]) == 0
    sft = tmp_path / "sft" / "checkpoints" / "last"
    assert (sft / "tokenizer.json").exists()
    assert cli.main(["train", "align", "--config", str(SMOKE), "run.name=align",
                     f"train.init_from={sft}", *tiny]) == 0
    before = load_file(str(sft / "model.safetensors"))
    after = load_file(str(tmp_path / "align" / "checkpoints" / "last" / "model.safetensors"))
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed and all(k.startswith("connectors.image.projector.") for k in changed)
