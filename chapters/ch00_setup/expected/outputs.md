# ch00: expected outputs

Recorded on 2026-12-24 on an Apple Silicon laptop. Your hardware lines will differ.

## `python summary.py --config configs/smoke.toml`

```text
Python      : 3.12.8 (Darwin arm64)
PyTorch     : 2.16.0
Accelerator : MPS
RAM         : 26 GB
Free disk   : 15 GB
Recommended track: Laptop track (16 GB RAM laptop, no GPU)
```

What must match: the "Recommended track" line exists, and the track fits the rules in
`curriculum/tracks.toml` (no 20 GB GPU: laptop; one: single-GPU; two or more: scale-up).
