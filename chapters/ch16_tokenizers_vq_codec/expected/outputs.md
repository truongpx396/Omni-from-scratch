# ch16: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU.

- **Exact:** the quantizer hand example, FSQ levels, bitrate arithmetic.
- **Close:** reconstruction errors and spectral losses (±10%).
- **Noisy:** times.

## Image tokenizer (`configs/vq_smoke.toml`, 400 steps, 7 s)

```text
reconstruction error 0.0038 on 64 unseen scenes; 256 codes per image; codebook used 43%
```

## Residual quantization (8 codebooks of 64 entries, 16-dimensional data)

| Codebooks | Bits | Mean squared error |
|---|---|---|
| 1 | 6 | 0.658 |
| 2 | 12 | 0.440 |
| 4 | 24 | 0.205 |
| 8 | 48 | 0.049 |

## Speech codec from scratch: `python summary.py --config configs/smoke.toml`

500 steps on tone speech, 8 codebooks of 256 entries at 12.5 frames per second (800 bits/s):

```text
spectral loss on held-out clips: silence 4.52, codec 0.85 (1 to 8 codebooks: 0.85-0.86)
```

The extra codebooks add nothing after one minute of training: the decoder is the limit, not the
quantizer (the latent errors above fall with every codebook). They matter after the full run.

## Full runs

Pending (see `PENDING`): `ch16/vq-image` and `ch16/rvq-codec`, with reconstruction metrics.
