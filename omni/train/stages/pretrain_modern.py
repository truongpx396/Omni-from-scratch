# GENERATED from chapters/ch06_modern_arch/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch06_modern_arch (see its README for the explanation)."""

import shutil

from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.prepare_text import prepare_shards
from omni.data.text import TokenData
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.tokenizers.bpe import BPETokenizer
from omni.train.loop import train


def run(cfg, resume=None, hooks=None, device="cpu"):
    """Tokenizer -> token shards -> ModernGPT -> train. Returns the training summary."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    text = cfg.resolve(cfg.data.path).read_bytes()[: cfg.data.max_bytes].decode("utf-8", "ignore")
    tok = (BPETokenizer.load(cfg.resolve(cfg.data.tokenizer)) if cfg.data.tokenizer
           else BPETokenizer.train(text, vocab_size=cfg.model.vocab_size))
    tok.save(run_dir / "tokenizer.json")
    cfg.model.vocab_size = tok.vocab_size
    prepare_shards(text, tok, run_dir / "data", cfg.data.val_fraction)
    model = ModernGPT(ModernConfig.from_config(cfg))
    summary = train(model, TokenData(run_dir / "data"), cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    print(f"checkpoint: {run_dir / 'checkpoints' / 'last'}")
    return summary
