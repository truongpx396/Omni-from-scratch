# ch09: scaling-law prediction (SC-007)

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU, with
`configs/sweep.toml`: modern models with 2 layers, heads of 16, 5 tokens per non-embedding
parameter, on the bundled 5 MB FineWeb-Edu sample (1.89 million training tokens).

## Sweep

| d_model | Non-embedding params | Tokens | Compute (FLOPs) | Val loss |
|---|---|---|---|---|
| 32 | 21k | 0.10M | 1.28e10 | 6.027 |
| 48 | 56k | 0.28M | 9.25e10 | 5.424 |
| 64 | 107k | 0.53M | 3.43e11 | 4.991 |
| 96 | 222k | 1.11M | 1.47e12 | 4.535 |
| 128 | 377k | 1.89M | 4.27e12 | 4.040 |

Fit: loss = E + A × C^(−α) with E = 0.0, A = 29.254, α = 0.067.

## Prediction, then the check

| | d_model | Compute | Val loss |
|---|---|---|---|
| Predicted before training | 224 | 4.15e13 (9.7x the largest sweep run) | 3.561 |
| Measured | 224 | 4.15e13 | 3.570 |

**Error: 0.2%** (target: at most 5%). The five sweep runs together cost 15% of the checked run.

Seed noise for d_model 64 (seeds 0, 1, 2): 4.991, 5.006, 5.081; spread 0.091, about 2%. So
errors of a few percent are normal; 0.2% is partly luck.

Reproduce:

```bash
uv run python chapters/ch09_scaling/summary.py --config chapters/ch09_scaling/configs/sweep.toml --check
```
