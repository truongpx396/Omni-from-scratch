# ch08: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU.

- **Exact:** "same outputs: True", both gradient checks, the bf16 and fp16 number ranges, and
  the Muon grouping (16 matrices, 36 tensors).
- **Close:** the singular-value band after Newton–Schulz (about 0.68 to 1.07); validation losses
  (±0.05).
- **Noisy:** every speed. They depend on the machine and on what else it is doing.

## Ladder on a laptop CPU (60 steps per rung, smoke config)

| Rung | Tokens/s | Speed-up | Val loss | Peak memory |
|---|---|---|---|---|
| baseline (Chapter 05) | 78,953 | 1.00x | 6.262 | n/a |
| + fused attention | 95,446 | 1.21x | 6.268 | n/a |
| + bf16 autocast | skipped: bf16 is slow on this device | | | |
| + fused AdamW | 104,292 | 1.32x | 6.271 | n/a |
| + torch.compile | 91,080 | 1.15x | 6.265 | n/a |
| + Muon | 60,767 | 0.77x | 5.439 | n/a |

AdamW versus Muon at 150 steps: validation loss 6.260 versus 4.894.

## Reference GPU ladder

Pending (see `PENDING`): one 24 GB GPU with `configs/full.toml`. Target: at least 3x the
baseline's speed at equal or better validation loss.
