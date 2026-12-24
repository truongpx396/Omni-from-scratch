# ch01: expected outputs

Recorded on 2026-12-24 with Python 3.12 and PyTorch 2.16.0 on an Apple Silicon laptop CPU.

- **Exact:** the broadcasting table, the hand derivatives (−3, 2, 1), and "gradients match PyTorch: True".
- **Close:** losses and accuracies (they can differ slightly between machines and versions).
- **Machine-dependent:** timings.

## Smoke run: `python summary.py --config configs/smoke.toml`

```text
step     0  loss 0.6892
step   200  loss 0.0409
step   400  loss 0.0108
step   600  loss 0.0085
step   800  loss 0.0078
step  1000  loss 0.0075
start loss should be near ln(2) = 0.6931; accuracy: 0.996
```

## Full run: `python summary.py --config configs/full.toml`

10,000 spiral points, 3 hidden layers of width 64, 3,000 steps. About 10 seconds on a laptop CPU.
The loss curve is in `reference_log.jsonl`. The final accuracy is 0.991.

The accepted range is accuracy ≥ 0.95, with the final loss below 0.1.
