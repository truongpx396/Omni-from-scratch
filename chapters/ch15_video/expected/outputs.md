# ch15: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU.

- **Exact:** frame times, token budgets, the time-aligned position ids, the interleaved layout,
  and the bundled clips (generated from seeds 0 to 4).
- **Variable:** accuracies on sound and on both senses at once. They change between runs with the
  same settings, because the tiny model sometimes finds the trick within the step budget and
  sometimes not.
- **Noisy:** times.

## Smoke run: `python summary.py --config configs/smoke.toml`

A Vision Transformer (48 wide, 1 layer, 4 tokens per frame at 2 frames per second), an audio encoder
(64 wide, 1 layer, 12.5 tokens per second, 4-second window) and a language model (128 wide, 2
layers), trained together from scratch for 1,500 steps, with time-aligned rotary positions and
2-second interleaving. Accuracy on 32 held-out clips:

| Question | Needs | This run | Range seen in 3 runs |
|---|---|---|---|
| what shape is it? | picture | 100% | 31–100% |
| what color was it at the start? | picture | 100% | 100% |
| which beep came first? | sound | 50% | 50–100% |
| what color was it during the low beep? | both, at one moment | 44% | 44–56% |
| what color was it during the high beep? | both, at one moment | 53% | 41–53% |

Chance is 33% for shape, 25% for colors, and 50% for the beep order. The 31% for shape came from a
shorter, 800-step run.

## Full run

Pending (see `PENDING`): real clips with sound, starting from Chapter 14's speech-in model.
