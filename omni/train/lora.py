# GENERATED from chapters/ch11_sft_lora/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch11_sft_lora (see its README for the explanation)."""

import copy

import torch
import torch.nn as nn

from omni.core.checkpoint import save_checkpoint
from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.train.loop import train
from omni.train.sft import chat_data, load_base

TARGETS = {"attention": ("q", "k", "v", "out"),
           "all-linear": ("q", "k", "v", "out", "gate", "up", "down")}


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank change (alpha / r) * B @ A."""

    def __init__(self, base, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base, self.scale, self.merged = base, alpha / r, False
        like = {"device": base.weight.device, "dtype": base.weight.dtype}  # where the base layer is
        self.A = nn.Parameter(torch.randn(r, base.in_features, **like) / base.in_features**0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, **like))
        self.drop = nn.Dropout(dropout)
        base.weight.requires_grad_(False)

    def delta(self):
        """The change this adapter adds to the weight matrix."""
        return self.scale * self.B @ self.A

    def forward(self, x):
        """Base output plus the low-rank path (skipped once merged into the weight)."""
        y = self.base(x)
        return y if self.merged else y + self.scale * (self.drop(x) @ self.A.T) @ self.B.T


@torch.no_grad()
def merge(self):
    """Add the change into the base weight; the low-rank path is then skipped."""
    if not self.merged:
        self.base.weight += self.delta()
        self.merged = True


@torch.no_grad()
def unmerge(self):
    """Take the change back out of the base weight."""
    if self.merged:
        self.base.weight -= self.delta()
        self.merged = False


LoRALinear.merge, LoRALinear.unmerge = merge, unmerge


def add_lora(model, r=8, alpha=16, targets="attention", dropout=0.0):
    """Freeze model, then wrap its target linear layers in LoRALinear; returns their names."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = []
    for parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and name in TARGETS[targets]:
                setattr(parent, name, LoRALinear(child, r, alpha, dropout))
                wrapped.append(f"{parent_name}.{name}")
    return wrapped


def adapters(model):
    """Every LoRALinear in the model."""
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def count_trainable(model):
    """(trainable parameters, all parameters); tied weights count once."""
    params = list(model.parameters())
    return sum(p.numel() for p in params if p.requires_grad), sum(p.numel() for p in params)


@torch.no_grad()
def fit_delta(layer, delta):
    """Set A and B so that delta() is the best rank-r approximation of `delta`."""
    u, s, vh = torch.linalg.svd(delta / layer.scale, full_matrices=False)
    r, root = layer.A.shape[0], s[:layer.A.shape[0]].sqrt()
    layer.B.copy_(u[:, :r] * root)
    layer.A.copy_(root[:, None] * vh[:r])


def strip_adapters(model):
    """Merge every adapter and put the plain nn.Linear back: a normal model again."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                child.merge()
                child.base.weight.requires_grad_(True)
                setattr(parent, name, child.base)
    return model


def train_lora(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a LoRA adapter on train.init_from; returns (model, tokenizer, data, summary)."""
    seed_everything(cfg.run.seed)
    model, tok = load_base(cfg, device)
    add_lora(model, cfg.lora.r, cfg.lora.alpha, cfg.lora.targets, cfg.lora.dropout)
    data, run_dir = chat_data(cfg, tok), make_run_dir(cfg)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    tok.save(run_dir / "checkpoints" / "last" / "tokenizer.json")
    merged = run_dir / "checkpoints" / "merged"
    save_checkpoint(merged, strip_adapters(copy.deepcopy(model)), config=cfg)
    tok.save(merged / "tokenizer.json")
    return model, tok, data, summary
