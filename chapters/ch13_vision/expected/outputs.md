# ch13: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU.

- **Exact:** the patch order, the round trip, token counts, tile grids, parameter counts, and the
  sample scene (generated from seed 0).
- **Close (±5 points):** held-out question accuracy. Seed and machine change it a little.
- **Noisy:** times.

## Smoke run: `python summary.py --config configs/smoke.toml`

A Vision Transformer (64 wide, 2 layers, 8 × 8 patches, pixel shuffle to 16 tokens) and a
language model (128 wide, 2 layers), trained together from scratch for 1,500 steps on fresh
synthetic scenes, half captions and half questions.

```text
loss 5.97 -> 0.20, held-out question accuracy 77%   (213 questions on 50 unseen images)
```

| Question kind | Accuracy |
|---|---|
| counting | 100% |
| color | 62% |
| place | 68% |
| existence | 84% |

Before training: 0%. Mistakes are mostly **binding** errors: the right shapes and places with the
colors swapped.

## Full runs

Pending (see `PENDING`): alignment and instruction tuning with the reused SigLIP2 encoder on Visual
Genome, and the from-scratch Vision Transformer (`configs/vit_tiny.toml`).
