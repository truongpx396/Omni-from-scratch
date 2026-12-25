"""Stage checks for Chapter 11: `omni train sft` and `lora` run, and `omni chat` uses the template."""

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
"""


def make_base(tmp_path):
    """A tiny base model checkpoint with its tokenizer, as Chapter 06 would save it."""
    tok = BPETokenizer.train("Say cat two times. cat cat. Write the word in capital letters." * 5,
                             300)
    (tmp_path / "base.toml").write_text(BASE_TOML.format(vocab=tok.vocab_size), encoding="utf-8")
    cfg = load_config(tmp_path / "base.toml")
    torch.manual_seed(0)
    folder = tmp_path / "base" / "last"
    save_checkpoint(folder, ModernGPT(ModernConfig.from_config(cfg)), config=cfg)
    tok.save(folder / "tokenizer.json")
    return folder


def stage_config(tmp_path, base, extra=""):
    """A short sft/lora config that starts from the tiny base."""
    text = (f'[run]\nname = "s"\nseed = 0\nout_dir = "{tmp_path.as_posix()}/runs"\n'
            f'[data]\npath = "task:ifeval-mini"\nseq_len = 64\n'
            f'[train]\ninit_from = "{base.as_posix()}"\nmax_steps = 4\nbatch_size = 4\n'
            f"[eval]\nevery_steps = 4\niters = 1\n{extra}")
    path = tmp_path / "stage.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_sft_stage_then_chat(tmp_path, capsys):
    base = make_base(tmp_path)
    assert cli.main(["train", "sft", "--config", str(stage_config(tmp_path, base))]) == 0
    ckpt = tmp_path / "runs" / "s" / "checkpoints" / "last"
    assert (ckpt / "tokenizer.json").exists()
    capsys.readouterr()
    assert cli.main(["chat", "--ckpt", str(ckpt), "--prompt", "Say cat two times.",
                     "--max-tokens", "3"]) == 0
    out = capsys.readouterr().out
    assert "Say cat two times." not in out  # chat mode answers; it does not echo the prompt


def test_lora_stage_saves_a_plain_merged_model(tmp_path):
    base = make_base(tmp_path)
    config = stage_config(tmp_path, base, '[lora]\nr = 2\nalpha = 4\ntargets = "all-linear"\n')
    assert cli.main(["train", "lora", "--config", str(config)]) == 0
    merged = tmp_path / "runs" / "s" / "checkpoints" / "merged"
    assert cli.main(["chat", "--ckpt", str(merged), "--prompt", "Hi", "--max-tokens", "2"]) == 0
