# GENERATED from chapters/ch05_pretraining/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch05_pretraining (see its README for the explanation)."""

import shutil

from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.prepare_text import prepare_shards
from omni.data.text import TokenData
from omni.nn.gpt import GPT, GPTConfig
from omni.tokenizers.bpe import BPETokenizer
from omni.train.loop import train


def run(cfg, resume=None, hooks=None, device="cpu"):
    """Tokenizer -> token shards -> GPT -> train. Returns the training summary."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    raw = cfg.resolve(cfg.data.path).read_bytes()[: cfg.data.max_bytes]
    text = raw.decode("utf-8", errors="ignore")
    if cfg.data.tokenizer:
        tok = BPETokenizer.load(cfg.resolve(cfg.data.tokenizer))
    else:
        tok = BPETokenizer.train(text, vocab_size=cfg.model.vocab_size)
    tok.save(run_dir / "tokenizer.json")
    cfg.model.vocab_size = tok.vocab_size  # a small text can yield fewer merges than asked for
    prepare_shards(text, tok, run_dir / "data", cfg.data.val_fraction)
    model = GPT(GPTConfig.from_config(cfg))
    summary = train(model, TokenData(run_dir / "data"), cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    print(f"checkpoint: {run_dir / 'checkpoints' / 'last'}")
    return summary
