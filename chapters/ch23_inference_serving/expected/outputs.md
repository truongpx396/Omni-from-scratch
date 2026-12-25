# ch23: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU (shared with other jobs).

- **Exact:** batched decoding equals one prompt at a time; speculative decoding equals the target's
  greedy output; text events come before audio events.
- **Close:** logits drift and scores.
- **Noisy:** every speed.

## Batching (Chapter 06's smoke model, 16 prompts, greedy)

| Batch size | Tokens per second |
|---|---|
| 1 | about 1,000 |
| 4 | about 3,800 |
| 16 | about 10,600 |

## Speculative decoding

Early-exit draft (the target's first of 2 blocks), 4 guesses per round: 24 tokens in 13 target
passes instead of 24, 0.8 guesses kept per pass, output identical to the target's.

## Quantization (Chapter 11's smoke model; int4 groups of 64)

| Weights | Size | Logits drift | Instruction following (ifeval-mini) |
|---|---|---|---|
| float32 | 2.32 MB | 0 | 88% |
| int8, per row | 1.34 MB | 0.006 | 88% |
| int4, groups of 64 | 1.18 MB | 0.075 | 87% |

The token embedding table, shared with the output layer, stays in float32 and is about 40% of this
small model; in large models it is a few percent, so the size ratios approach 4× and 8×. The
quantized layers are slower here, because they rebuild float weights in Python on every call.

## Server

`/health`, `/v1/chat` and `/v1/realtime` answer; with a speaking model, an `interrupt` stops audio
within a few milliseconds (the tests require < 200 ms), and `turn.done` reports
`latency_ms.first_token` and `first_audio`.

## Full run

The reference latency of the full `ch17/thinker-talker` model on a 24 GB GPU (target: first audio
under 1,000 ms, SC-005) is measured with the capstone (Chapter 24).
