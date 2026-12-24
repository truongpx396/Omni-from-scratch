# ch02: expected outputs

Recorded on 2026-12-24 with Python 3.12 on an Apple Silicon laptop CPU.

- **Exact:** the UTF-8 bytes, the hand merges `[(97, 97), (97, 98), (256, 257)]`, "same merges: True"
  and "round trip: True". Training is deterministic, so token ids also match exactly.
- **Machine-dependent:** timings.

## Smoke run: `python summary.py --config configs/smoke.toml`

```text
trained 3832 merges on 1,000,000 bytes -> runs/ch02-smoke/tokenizer.json
round trip: True   bytes per token: 3.29
```

## Compression on held-out sample text

| Vocabulary | Bytes per token |
|---|---|
| 512 | 2.01 |
| 1,024 | 2.47 |
| 2,048 | 2.89 |
| 4,096 | 3.30 |
