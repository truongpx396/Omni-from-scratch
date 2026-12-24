# Experiment log

One entry per experiment, newest first. Every change to a reference config needs an entry.

Use this format:

```markdown
## YYYY-MM-DD: short title

- **Question:** what you wanted to find out.
- **Change:** what you changed (config diff, code commit).
- **Result:** the numbers (loss, throughput, memory, time, cost), with hardware.
- **Decision:** what you will do next, and why.
```

## 2026-12-24: release R1 smoke runs (quickstart V1 + V2)

- **Question:** do chapters 00–05 meet their smoke budgets, and does the text MVP work end to end?
- **Change:** first runs of the new chapters, from the repository root, on an Apple Silicon laptop
  CPU with PyTorch 2.16.0.
- **Result:**
  - `build_chapters --check` and `check_chapters`: pass (7 chapters and appendices).
  - ch01 smoke: spiral accuracy 0.996 in 3 s. Full config: accuracy 0.991 in 10 s (reference log
    saved).
  - ch02 smoke: 3,832 merges on 1 MB in 1 s, 3.29 bytes per token, exact round trip.
  - ch05 smoke: loss 7.64 to 4.81 (37% drop), validation 4.91, in 28 to 80 s.
  - `omni chat` on the ch05 smoke checkpoint writes English-like nonsense, as expected at this size.
  - Full CPU test suite: 248 passed in 127 s. GPT-2 compatibility test (network): logits match
    `transformers` within 1.4e-4.
  - The ch05 smoke config first dropped only 28%. Batch 32, 1,000 steps and learning rate 0.005
    give 37% with a clear margin over the 30% target.
- **Decision:** release R1 is ready, except the GPU full runs: ch05 (T073) and the ch02 32k
  tokenizer, both marked PENDING with owners.

## 2026-12-24: pilot chapter 03 timing baseline

- **Question:** does the pilot chapter meet the smoke-run budget on a laptop?
- **Change:** none (first run).
- **Result:** the full chapter runs in about 1.4 s on an Apple Silicon laptop CPU. Its 17 tests
  pass in 2.7 s. The fused attention kernel is 2.1× faster than the naive version (2.8 ms vs.
  1.3 ms, 4 × 256 tokens × 256 dimensions).
- **Decision:** keep the smoke budget at < 10 minutes per chapter. It leaves plenty of room.
