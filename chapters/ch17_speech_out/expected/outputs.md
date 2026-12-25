# ch17: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU.

- **Exact:** the delay-pattern example and round trip; streaming equals offline generation.
- **Close (±5 points):** held-out accuracy.
- **Noisy:** times and latencies.

## Smoke run: `python summary.py --config configs/smoke.toml`

A Talker (128 wide, 2 layers, 4 codebooks of Chapter 16's codec) conditioned on a frozen 64-wide
Thinker, trained for 600 steps on answers spoken by the built-in tone voice:

```text
held-out answers spoken frame-exact: 95%; codes right: 95.6%   (20 answers it never saw)
first audio after 6 ms; a 0.56 s answer written in 11 ms
```

After only 200 steps: 5% frame-exact. A low average loss is not enough; free-running speech needs
every code right in a row.

## Full run

Pending (see `PENDING`): Chapter 14's speech-in model as the Thinker, the reused Mimi codec, and a
real built-in voice. The first-audio latency on the reference GPU will be recorded here.
