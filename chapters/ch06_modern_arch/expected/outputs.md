# ch06: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU.

- **Exact:** the RoPE and RMSNorm hand examples; "cache matches full forward: True".
- **Close (±0.1):** validation losses. Seed-to-seed spread at this size is about 0.2.
- **Noisy:** tokens per second (it depends on what else the laptop is doing).

## Test drive (400 steps × 16 × 128 tokens, ablation config)

| Variant | Val loss | Params | Cache per token |
|---|---|---|---|
| baseline (Chapter 04) | 5.788 | 1.07M | 2,048 B |
| + rotary positions | 5.398 | 1.05M | 2,048 B |
| + RMSNorm | 5.414 | 1.05M | 2,048 B |
| + SwiGLU | 5.463 | 1.02M | 2,048 B |
| + grouped-query (2 kv) | 5.544 | 0.95M | 1,024 B |
| + QK-norm | 5.494 | 0.95M | 1,024 B |
| latent attention (32) | 4.959 | 0.94M | 256 B |
| experts (4, top 2) | 5.436 | 2.43M | 1,024 B |

Second seed for the attention variants: grouped queries 5.349, standard heads 5.491, latent 5.020.

## Smoke run: `python summary.py --config configs/smoke.toml`

```text
loss 7.65 -> 4.50 (dropped 41%), validation 4.66
```

Chapter 05's smoke run reached 4.91 on the same data, steps and size.
