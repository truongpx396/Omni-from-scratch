# Bonus 01: run Qwen3 weights in your own model (optional)

Qwen3's small models use the same parts you built: rotary positions, RMSNorm, SwiGLU, grouped-query
attention and QK-norm. Its weights load into `ModernGPT` with a renaming table, like Chapter 04's
GPT-2 loader. The chapter test `test_modern_model_matches_transformers_llama` shows the mapping for
Llama, which Qwen3 follows.

Steps:

1. Download `Qwen/Qwen3-0.6B` with `transformers` (about 1.2 GB).
2. Build `ModernConfig(vocab_size=151936, d_model=1024, n_layers=28, n_heads=16, n_kv_heads=8,
   ffn_hidden=3072, qk_norm=True, rope_base=1_000_000, norm_eps=1e-6)`. Its head size is 128, not
   1024/16 = 64, so set the attention layers' sizes to match the checkpoint.
3. Copy `q_norm` and `k_norm` into `QKNorm`, and the other weights as in the chapter test.
4. Compare logits with `transformers` on one sentence; they should agree within 1e-3.

Step 2's head size is the one real difference. Changing `GroupedQueryAttention` to accept an
explicit `head_dim` is a good extension exercise.
