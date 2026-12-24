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

## 2026-12-24: pilot chapter 03 timing baseline

- **Question:** does the pilot chapter meet the smoke-run budget on a laptop?
- **Change:** none (first run).
- **Result:** the full chapter runs in about 1.4 s on an Apple Silicon laptop CPU. Its 17 tests
  pass in 2.7 s. The fused attention kernel is 2.1× faster than the naive version (2.8 ms vs.
  1.3 ms, 4 × 256 tokens × 256 dimensions).
- **Decision:** keep the smoke budget at < 10 minutes per chapter. It leaves plenty of room.
