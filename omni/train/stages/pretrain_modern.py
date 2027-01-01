# GENERATED from chapters/ch06_modern_arch/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch06_modern_arch (see its README for the explanation)."""

import shutil

from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.text import TokenData
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.train.loop import train
from omni.train.stages.pretrain import prepared_data


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Tokenizer -> token shards -> ModernGPT -> train. Returns the training summary."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    tok = prepared_data(cfg, run_dir)  # Chapter 05's helper: reused when a run restarts
    cfg.model.vocab_size = tok.vocab_size
    model = ModernGPT(ModernConfig.from_config(cfg))
    summary = train(model, TokenData(run_dir / "data"), cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    print(f"checkpoint: {run_dir / 'checkpoints' / 'last'}")
    return summary
