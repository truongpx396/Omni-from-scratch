# ch18: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU (shared with other work,
so times are high).

- **Exact:** the turn-taking history and the 60 ms barge-in stop in simulation; the dialogue
  layout.
- **Close (±5 points, ±1 frame):** reply accuracy and stop timing.
- **Noisy:** times.

## Half duplex (simulation, 20 ms frames)

```text
playback stopped 60 ms after the user spoke; answers 420 ms after the user stops
```

## Full duplex: `python summary.py --config configs/smoke.toml`

A duplex model (128 wide, 3 layers, 2 codebooks of Chapter 16's codec) trained for 600 steps on
generated dialogues, run live on 30 dialogues it never heard:

```text
replies right: 95%
stop after a cut: median 240 ms, 10/26 within 160 ms
answer start vs. the learned 0.3 s pause: median +0 ms
```

## Full run

Pending (see `PENDING`): two-channel dialogue with Mimi, starting from Chapter 17's Thinker-Talker.
