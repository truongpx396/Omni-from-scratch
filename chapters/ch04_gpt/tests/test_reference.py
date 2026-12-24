"""Reference tests: parameter and FLOP counts, and (with network) GPT-2 logits vs transformers."""

import pytest
import torch

from omni.nn.gpt import GPT, GPTConfig, flops_per_token, load_gpt2_state_dict, param_count


@pytest.mark.parametrize("cfg", [
    GPTConfig(vocab_size=100, seq_len=16, d_model=32, n_layers=2, n_heads=4),
    GPTConfig(vocab_size=1000, seq_len=64, d_model=64, n_layers=3, n_heads=8),
    GPTConfig(vocab_size=50257, seq_len=1024, d_model=768, n_layers=12, n_heads=12),
])
def test_param_formula_matches_numel(cfg):
    model = GPT(cfg)
    assert param_count(cfg) == sum(p.numel() for p in model.parameters())


def test_gpt2_small_has_124m_parameters():
    cfg = GPTConfig(vocab_size=50257, seq_len=1024, d_model=768, n_layers=12, n_heads=12)
    assert param_count(cfg) == 124_439_808


def test_flops_formula_matches_layer_shapes():
    """Training FLOPs = 3 × forward; forward = 2 × (matmul weights) + attention scores and mixing."""
    cfg = GPTConfig(vocab_size=500, seq_len=32, d_model=64, n_layers=3, n_heads=4)
    model = GPT(cfg)
    matmul = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear))
    forward = 2 * matmul + 4 * cfg.n_layers * cfg.d_model * cfg.seq_len
    assert flops_per_token(cfg, training=False) == forward
    assert flops_per_token(cfg, training=True) == 3 * forward


def test_weights_are_tied():
    model = GPT(GPTConfig(vocab_size=50, seq_len=8, d_model=16, n_layers=1, n_heads=2))
    assert model.head.weight is model.tok_emb.weight


@pytest.mark.net
def test_gpt2_logits_match_transformers():
    """With GPT-2 small weights, our logits match Hugging Face's GPT2LMHeadModel within 1e-3.

    Logits are about 100 in size, so 1e-3 is roughly one part in 100,000: float32 rounding.
    """
    transformers = pytest.importorskip("transformers")
    ref = transformers.GPT2LMHeadModel.from_pretrained("gpt2").eval()
    cfg = GPTConfig(vocab_size=50257, seq_len=1024, d_model=768, n_layers=12, n_heads=12)
    ours = GPT(cfg).eval()
    load_gpt2_state_dict(ours, ref.state_dict())
    idx = torch.tensor([[464, 2068, 7586, 21831, 18045, 625, 262, 16931, 3290, 13]])
    with torch.no_grad():
        expected = ref(idx).logits
        got, _ = ours(idx)
    assert (got - expected).abs().max().item() < 1e-3
