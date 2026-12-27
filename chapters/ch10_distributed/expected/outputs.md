# ch10: expected outputs

Recorded on 2026-12-26 with PyTorch 2.16.0 on an Apple Silicon laptop CPU, with simulated ranks
(gloo).

- **Exact:** every equivalence check (data parallel, FSDP round trip, tensor, pipeline, context and
  expert parallel) prints True on 2 and 4 ranks; the 1F1B orders below.
- **Close:** the losses of the distributed smoke runs.
- **Noisy:** times.

## Collectives, 2 ranks

```text
rank 0: all-reduce [4, 6], all-gather [1, 2, 3, 4], reduce-scatter [6, 8], all-to-all [0, 10]
rank 1: all-reduce [4, 6], all-gather [1, 2, 3, 4], reduce-scatter [10, 12], all-to-all [1, 11]
```

## 1F1B, 2 stages, 4 micro-batches

```text
stage 0: F0 F1 B0 F2 B1 F3 B2 B3
stage 1: F0 B0 F1 B1 F2 B2 F3 B3
```

## Distributed smoke training (`configs/smoke.toml`, 60 steps)

| Strategy | Ranks | Final loss by rank |
|---|---|---|
| data parallel | 2 | 5.39, 5.35 |
| fully sharded | 2 | 5.39, 5.35 (the same as data parallel) |
| fully sharded (summary, 40 steps) | 4 | 5.35, 5.35, 5.34, 5.34 |

FSDP holds 50% of the weights per rank on 2 ranks and 25% on 4.

## Scaling efficiency on GPUs

Pending (see `PENDING`): tokens per second on 1 and 2 GPUs with data parallelism and FSDP.
