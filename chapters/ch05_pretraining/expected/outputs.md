# ch05: expected outputs

Recorded on 2026-12-24 with Python 3.12 and PyTorch 2.16.0 on an Apple Silicon laptop CPU.

- **Exact:** the hand losses `[0.357, 2.303]`, the shard sizes, and the learning-rate table.
- **Close (about ±0.1):** training and validation losses.
- **Random or machine-dependent:** sample text and tokens per second.

## Smoke run: `python summary.py --config configs/smoke.toml`

About 80 seconds on a laptop CPU: tokenizer, shards and 1,000 steps.

```text
step    500 | loss 5.157 | lr 0.002867 | val_loss 5.233
step   1000 | loss 4.812 | lr 0.0005 | val_loss 4.906
loss 7.64 -> 4.81 (dropped 37%), validation 4.91
```

The accepted range is a drop of at least 30% (checked by `tests/test_smoke.py`), with the final
validation loss between 4.7 and 5.1.

## Full run

Pending. See `PENDING` and `docs/targets.md` (US1-S3).
