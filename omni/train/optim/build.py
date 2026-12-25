# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch08_efficiency (see its README for the explanation)."""

import torch

from omni.train.optim.muon import MuonAdamW


def split_params(model):
    """Return (muon, adamw) lists: hidden 2-D matrices go to Muon, everything else to AdamW."""
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            hidden_matrix = p.dim() == 2 and not any(k in name for k in ("emb", "head"))
            (muon if hidden_matrix else adamw).append(p)
    return muon, adamw


def build_optimizer(model, cfg):
    """The optimizer that optim.name asks for: adamw, muon+adamw or sgd."""
    o = cfg.optim
    if o.name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=o.lr, momentum=0.9)
    muon, adamw = split_params(model) if o.name == "muon+adamw" else ([], list(model.parameters()))
    groups = [{"params": [p for p in adamw if p.dim() >= 2], "weight_decay": o.weight_decay},
              {"params": [p for p in adamw if p.dim() < 2], "weight_decay": 0.0}]
    if o.name == "adamw":
        return torch.optim.AdamW([g for g in groups if g["params"]], lr=o.lr,
                                 betas=tuple(o.betas), fused=o.fused or None)
    groups.append({"params": muon, "use_muon": True, "lr_scale": o.muon_lr / o.lr,
                   "weight_decay": o.weight_decay})
    return MuonAdamW([g for g in groups if g["params"]], lr=o.lr, betas=o.betas)
