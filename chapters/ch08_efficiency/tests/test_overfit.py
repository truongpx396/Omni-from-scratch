"""Overfit test: Muon + AdamW drives a tiny model's loss on one batch close to zero."""

import torch

from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.train.optim.build import split_params
from omni.train.optim.muon import MuonAdamW


def test_muon_overfits_one_batch():
    torch.manual_seed(0)
    model = ModernGPT(ModernConfig(vocab_size=64, seq_len=16, d_model=64, n_layers=2, n_heads=4))
    muon, adamw = split_params(model)
    opt = MuonAdamW([{"params": muon, "use_muon": True, "lr_scale": 10.0},
                     {"params": adamw}], lr=3e-3)
    tokens = torch.randint(0, 64, (4, 17), generator=torch.Generator().manual_seed(0))
    x, y = tokens[:, :-1], tokens[:, 1:]
    for _ in range(150):
        loss = model(x, y)[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < 0.1
