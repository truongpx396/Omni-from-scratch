# ch09: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU.

- **Exact:** the hand example, the recovered law, the Chinchilla split and the planner rows.
- **Close (±0.1):** sweep losses; the seed spread is about 0.09.
- **Noisy:** run times.

The sweep, the fit and the 10x check are in `prediction.md`.

## Planner

```text
rtx4090-24gb   3.0 h  $ 1.20      72M params    1.4B tokens   11 layers x 768
h100-80gb      8.0 h  $20.00     308M params    6.2B tokens   18 layers x 1216
```
