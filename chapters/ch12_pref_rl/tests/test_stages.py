"""Stage checks for Chapter 12: `omni train dpo` and `grpo` run and save a policy chat can load."""

import pytest
import torch

from omni.cli import main as cli
from omni.core.checkpoint import save_checkpoint
from omni.core.config import load_config
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.tokenizers.bpe import BPETokenizer

BASE_TOML = """
[run]
name = "base"
seed = 0
[data]
seq_len = 64
[model]
arch = "gpt_modern"
pos = "rope"  # like Chapter 06's model
vocab_size = {vocab}
d_model = 32
n_layers = 1
n_heads = 4
[train]
stage = "sft"
"""


def make_start(tmp_path):
    """A tiny fine-tuned-model checkpoint with its tokenizer, as Chapter 11 would save it."""
    tok = BPETokenizer.train("Tom has 3 pens and gets 4 more. How many pens? 3 + 4 = 7. #### 7 " * 5,
                             300)
    (tmp_path / "base.toml").write_text(BASE_TOML.format(vocab=tok.vocab_size), encoding="utf-8")
    cfg = load_config(tmp_path / "base.toml")
    torch.manual_seed(0)
    folder = tmp_path / "start" / "last"
    save_checkpoint(folder, ModernGPT(ModernConfig.from_config(cfg)), config=cfg)
    tok.save(folder / "tokenizer.json")
    return folder


@pytest.mark.parametrize("stage", ["dpo", "grpo"])
def test_stage_runs_and_saves_a_policy(tmp_path, stage):
    start = make_start(tmp_path)
    text = (f'[run]\nname = "s"\nseed = 0\nout_dir = "{tmp_path.as_posix()}/runs"\n'
            f'[data]\npath = "task:gsm8k-mini"\n'
            f'[train]\ninit_from = "{start.as_posix()}"\nmax_steps = 2\nbatch_size = 2\n'
            f"[dpo]\npairs = 4\n[grpo]\ngroup_size = 4\nmax_new_tokens = 4\n"
            f"[eval]\nevery_steps = 2\niters = 1\n[log]\nevery_steps = 1\n")
    (tmp_path / "stage.toml").write_text(text, encoding="utf-8")
    if stage == "dpo":  # an untrained model is rarely right: make every pair from forced samples
        from omni.train import dpo

        original = dpo.build_pairs

        def fake_pairs(model, tok, draw, score, n_pairs, *args, **kwargs):
            """Pairs with a fixed chosen and rejected answer."""
            end = tok.special["<|im_end|>"]
            return [{"prompt": [1, 2], "chosen": tok.encode("#### 7") + [end],
                     "rejected": tok.encode("#### 8") + [end]}] * n_pairs

        dpo.build_pairs = fake_pairs
    try:
        assert cli.main(["train", stage, "--config", str(tmp_path / "stage.toml")]) == 0
    finally:
        if stage == "dpo":
            dpo.build_pairs = original
    policy = tmp_path / "runs" / "s" / "checkpoints" / "policy"
    assert cli.main(["chat", "--ckpt", str(policy), "--prompt", "Hi", "--max-tokens", "2"]) == 0
