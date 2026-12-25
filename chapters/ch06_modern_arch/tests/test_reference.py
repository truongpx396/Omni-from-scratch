"""Reference tests for the modern building blocks."""

import pytest
import torch
import torch.nn.functional as F

from omni.nn.attention import MultiHeadAttention
from omni.nn.modern.gqa import GroupedQueryAttention
from omni.nn.modern.mla import MultiHeadLatentAttention, kv_cache_bytes
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.nn.modern.moe import MoE, load_balance_loss
from omni.nn.modern.qknorm import QKNorm
from omni.nn.modern.rmsnorm import RMSNorm
from omni.nn.modern.rope import apply_rope, rope_cache
from omni.nn.modern.swiglu import SwiGLU


def test_rope_matches_complex_numbers_and_keeps_norms():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 8)  # (batch, heads, tokens, head_dim)
    cos, sin = rope_cache(5, 8)
    out = apply_rope(x, cos, sin)
    # Complex view: pair dimension i with dimension i + d/2, rotate by angle pos * theta_i.
    z = torch.complex(x[..., :4], x[..., 4:])
    theta = 1.0 / (10000 ** (torch.arange(0, 8, 2).float() / 8))
    angles = torch.arange(5).float()[:, None] * theta[None, :]
    rotated = z * torch.polar(torch.ones_like(angles), angles)
    expected = torch.cat([rotated.real, rotated.imag], dim=-1)
    assert torch.allclose(out, expected, atol=1e-6)
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_rope_depends_only_on_relative_position():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    cos, sin = rope_cache(20, 8)
    def score(i, j):
        """Dot product of q at position i and k at position j."""
        qi = apply_rope(q, cos[i:i + 1], sin[i:i + 1])
        kj = apply_rope(k, cos[j:j + 1], sin[j:j + 1])
        return (qi * kj).sum().item()
    assert score(3, 1) == pytest.approx(score(13, 11), abs=1e-5)


def test_rmsnorm_matches_torch():
    torch.manual_seed(0)
    x = torch.randn(4, 16)
    ours, ref = RMSNorm(16, eps=1e-6), torch.nn.RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        ours.weight.copy_(torch.rand(16))
        ref.weight.copy_(ours.weight)
    assert torch.allclose(ours(x), ref(x), atol=1e-6)


def test_swiglu_matches_formula():
    torch.manual_seed(0)
    ffn, x = SwiGLU(16, 40), torch.randn(3, 16)
    expected = ffn.down(F.silu(ffn.gate(x)) * ffn.up(x))
    assert torch.allclose(ffn(x), expected)


def test_gqa_with_all_heads_equals_mha():
    """With n_kv_heads == n_heads and no rotary positions, GQA is plain multi-head attention."""
    torch.manual_seed(0)
    gqa = GroupedQueryAttention(32, n_heads=4, n_kv_heads=4, rope=False)
    mha = MultiHeadAttention(32, n_heads=4)
    with torch.no_grad():
        mha.qkv.weight.copy_(torch.cat([gqa.q.weight, gqa.k.weight, gqa.v.weight]))
        mha.qkv.bias.zero_()
        mha.out.weight.copy_(gqa.out.weight)
        mha.out.bias.zero_()
    x = torch.randn(2, 7, 32)
    assert torch.allclose(gqa(x)[0], mha(x), atol=1e-5)


def test_gqa_shares_keys_across_groups():
    gqa = GroupedQueryAttention(64, n_heads=8, n_kv_heads=2)
    assert gqa.k.weight.shape == (2 * 8, 64)  # 2 key heads of size 8 instead of 8


def test_mla_shape_and_cache_size():
    mla = MultiHeadLatentAttention(64, n_heads=8, d_latent=16)
    out, cache = mla(torch.randn(2, 5, 64))
    assert out.shape == (2, 5, 64)
    assert cache.shape == (2, 5, 16)  # only the latent is cached
    assert kv_cache_bytes(1000, n_layers=4, d_latent=16) == 1000 * 4 * 16 * 2
    assert kv_cache_bytes(1000, n_layers=4, n_kv_heads=8, head_dim=8) == 1000 * 4 * 2 * 8 * 8 * 2


def test_qk_norm_gives_unit_rms_per_head():
    norm = QKNorm(8)
    q, k = norm(torch.randn(2, 4, 5, 8) * 30, torch.randn(2, 4, 5, 8) * 30)
    rms = q.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


def test_moe_routes_to_the_top_k_logits():
    torch.manual_seed(0)
    moe = MoE(16, 32, n_experts=4, top_k=2)
    x = torch.randn(10, 16)
    weights, experts, logits = moe.route(x)
    assert torch.equal(experts.sort(-1).values, logits.topk(2, -1).indices.sort(-1).values)
    assert torch.allclose(weights.sum(-1), torch.ones(10))


def test_load_balance_loss_formula():
    """n_experts * sum_i(fraction of tokens sent to i * mean router probability of i)."""
    probs = torch.tensor([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    experts = torch.tensor([[0], [0], [1], [2]])
    fraction = torch.tensor([0.5, 0.25, 0.25])
    mean_prob = probs.mean(0)
    expected = 3 * (fraction * mean_prob).sum()
    assert load_balance_loss(probs, experts, 3).item() == pytest.approx(expected.item())


def test_modern_model_matches_transformers_llama():
    """Our model, set up like Llama, gives the same logits as transformers' LlamaForCausalLM."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    hf_cfg = transformers.LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=160, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=True, attention_bias=False,
    )
    ref = transformers.LlamaForCausalLM(hf_cfg).eval()
    ours = ModernGPT(ModernConfig(vocab_size=128, seq_len=64, d_model=64, n_layers=2, n_heads=4,
                                  n_kv_heads=2, ffn_hidden=160, norm_eps=1e-6)).eval()
    sd = ref.state_dict()
    with torch.no_grad():
        ours.tok_emb.weight.copy_(sd["model.embed_tokens.weight"])
        ours.norm.weight.copy_(sd["model.norm.weight"])
        for i, block in enumerate(ours.blocks):
            p = f"model.layers.{i}."
            block.norm1.weight.copy_(sd[p + "input_layernorm.weight"])
            block.norm2.weight.copy_(sd[p + "post_attention_layernorm.weight"])
            for ours_name, hf_name in [("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"),
                                       ("out", "o_proj")]:
                getattr(block.attn, ours_name).weight.copy_(sd[p + f"self_attn.{hf_name}.weight"])
            for ours_name, hf_name in [("gate", "gate_proj"), ("up", "up_proj"),
                                       ("down", "down_proj")]:
                getattr(block.ffn, ours_name).weight.copy_(sd[p + f"mlp.{hf_name}.weight"])
    idx = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        expected = ref(idx).logits
        got, _ = ours(idx)
    assert (got - expected).abs().max().item() < 1e-4
