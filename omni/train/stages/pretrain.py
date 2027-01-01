# GENERATED from chapters/ch05_pretraining/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch05_pretraining (see its README for the explanation)."""

import json
import shutil

from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.prepare_text import prepare_shards
from omni.data.text import TokenData
from omni.nn.gpt import GPT, GPTConfig
from omni.tokenizers.bpe import BPETokenizer
from omni.train.loop import train


def prepared_data(cfg, run_dir):
    """Tokenizer and token shards in run_dir: reused if built from the same settings, else built."""
    source = {"path": str(cfg.data.path), "max_bytes": cfg.data.max_bytes,
              "tokenizer": cfg.data.tokenizer, "vocab_size": cfg.model.vocab_size,
              "val_fraction": cfg.data.val_fraction}
    stamp = run_dir / "data" / "source.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) == source:
        return BPETokenizer.load(run_dir / "tokenizer.json")  # a restarted run skips this work
    raw = cfg.resolve(cfg.data.path).read_bytes()[: cfg.data.max_bytes]
    text = raw.decode("utf-8", errors="ignore")
    if cfg.data.tokenizer:
        tok = BPETokenizer.load(cfg.resolve(cfg.data.tokenizer))
    else:
        tok = BPETokenizer.train(text, vocab_size=cfg.model.vocab_size)
    tok.save(run_dir / "tokenizer.json")
    prepare_shards(text, tok, run_dir / "data", cfg.data.val_fraction)
    stamp.write_text(json.dumps(source), encoding="utf-8")  # last: only finished work counts
    return tok


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Tokenizer -> token shards -> GPT -> train. Returns the training summary."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    tok = prepared_data(cfg, run_dir)
    cfg.model.vocab_size = tok.vocab_size  # a small text can yield fewer merges than asked for
    model = GPT(GPTConfig.from_config(cfg))
    summary = train(model, TokenData(run_dir / "data"), cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    print(f"checkpoint: {run_dir / 'checkpoints' / 'last'}")
    return summary
