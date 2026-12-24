# Appendix A: expected outputs

Recorded on 2026-12-24 with PyTorch 2.16.0 on an Apple Silicon laptop.

- **Exact:** shapes, the matrix product, the derivative (6.0), the parameter count (33), and
  "loaded weights equal the originals: True".
- **Close:** the final loss (below 0.01) and the prediction for 1 + 2 (within 0.2 of 3).
- **Machine-dependent:** the device name.

## `python summary.py --config configs/smoke.toml`

```text
final loss: 0.0017   1 + 2 = 3.03
```
