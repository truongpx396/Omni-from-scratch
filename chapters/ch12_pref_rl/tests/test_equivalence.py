"""Equivalence check for Chapter 12: the cached rollout engine samples exactly what a slow one does."""

import pytest
import torch

from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.train.rollout import sample_group


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_kv_cache_rollouts_equal_no_cache_sampling_under_a_fixed_seed(temperature):
    torch.manual_seed(0)
    model = ModernGPT(ModernConfig(vocab_size=40, seq_len=64, d_model=32, n_layers=2, n_heads=4,
                                   n_kv_heads=2)).eval()
    runs = []
    for use_cache in (True, False):
        gen = torch.Generator().manual_seed(7)
        runs.append(sample_group(model, [1, 2, 3, 4], 6, 20, temperature, stop_id=39, pad_id=0,
                                 generator=gen, use_cache=use_cache))
    assert torch.equal(runs[0], runs[1])
    assert runs[0].shape[0] == 6
