"""Equivalence tests: the KV cache and a one-expert MoE change speed, not results."""

import torch

from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.nn.modern.moe import MoE


def test_kv_cache_decode_equals_full_forward():
    torch.manual_seed(0)
    model = ModernGPT(ModernConfig(vocab_size=50, seq_len=64, d_model=32, n_layers=2, n_heads=4,
                                   n_kv_heads=2, qk_norm=True)).eval()
    idx = torch.randint(0, 50, (1, 40))
    with torch.no_grad():
        full, _ = model(idx)
        cache = model.new_cache()
        logits, _ = model(idx[:, :8], cache=cache)  # prefill 8 tokens
        steps = [logits[:, -1]]
        for t in range(8, 40):  # then 32 single-token steps
            logits, _ = model(idx[:, t:t + 1], cache=cache)
            steps.append(logits[:, -1])
    cached = torch.stack(steps[:-1], dim=1)
    assert torch.allclose(cached, full[:, 7:39], atol=1e-4)


def test_one_expert_moe_equals_dense_swiglu():
    torch.manual_seed(0)
    moe = MoE(16, 32, n_experts=1, top_k=1)
    x = torch.randn(2, 6, 16)
    out, _ = moe(x)
    assert torch.allclose(out, moe.experts[0](x), atol=1e-6)


def test_mla_cache_decode_equals_full_forward():
    torch.manual_seed(0)
    model = ModernGPT(ModernConfig(vocab_size=50, seq_len=64, d_model=32, n_layers=2, n_heads=4,
                                   attention="mla", d_latent=8)).eval()
    idx = torch.randint(0, 50, (1, 20))
    with torch.no_grad():
        full, _ = model(idx)
        cache = model.new_cache()
        model(idx[:, :10], cache=cache)
        logits, _ = model(idx[:, 10:11], cache=cache)
    assert torch.allclose(logits[:, -1], full[:, 10], atol=1e-4)


def test_document_mask_blocks_attention_across_documents():
    """Packed documents (Chapter 07): with a document mask, each document is unaffected by others."""
    torch.manual_seed(0)
    model = ModernGPT(ModernConfig(vocab_size=50, seq_len=64, d_model=32, n_layers=2, n_heads=4)).eval()
    a, b = torch.randint(0, 50, (1, 6)), torch.randint(0, 50, (1, 9))
    packed = torch.cat([a, b], dim=1)
    doc_ids = torch.tensor([[0] * 6 + [1] * 9])
    with torch.no_grad():
        both, _ = model(packed, doc_ids=doc_ids)
        alone, _ = model(b)
    assert torch.allclose(both[:, 6:], alone, atol=1e-4)  # rotary positions are relative
