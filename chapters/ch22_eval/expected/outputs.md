# ch22: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU, on the smoke checkpoints
of the earlier chapters (each trained with its chapter's `configs/smoke.toml`).

- **Exact:** the runner checks (right passes, wrong fails, an endless loop is stopped); the
  normalization and CIDEr-lite examples; the planted contamination is found.
- **Close (±5 points):** the task scores.
- **Noisy:** latency and memory.

## Scores

| Checkpoint (kind) | Task | Score |
|---|---|---|
| ch06-smoke (text) | core-mini | 12% to 22% (chance 25%; 95% bootstrap interval 10% to 38%) |
| ch06-smoke (text) | humaneval-mini | 0% |
| ch11-sft-smoke (chat) | ifeval-mini | 88% (the same as Chapter 11) |
| ch11-sft-smoke (chat) | gsm8k-mini | 0% (never trained on math) |
| ch13-smoke (image) | vqa-mini | 70% |
| ch13-smoke (image) | caption CIDEr-lite | 0.00 (trained on questions only) |
| ch14-smoke (speech recognizer) | wer-librispeech-mini (tone speech) | WER 0.00 |
| ch14-speech-lm (speech in) | wer-librispeech-mini (spoken commands) | WER 0.00 |
| ch15-smoke (audio-video) | avqa-mini | 72% |
| ch17-smoke (speech out) | tts-intelligibility | WER 1.00, reference WER 1.00: not meaningful |

Every task that does not fit a checkpoint's kind is listed as skipped, with the reason.

The intelligibility row is the lesson of section 6. Chapter 14's recognizer was trained on random
letters with a different tone timing. It cannot read Chapter 17's built-in voice even when the voice
is clean, so its verdict on the Talker's speech carries no information.

## Latency and memory

Chapter 06's smoke model, 32-token prompt, greedy, on the laptop CPU: first token about 1 ms,
about 1,500 tokens per second; peak process memory about 310 MB.

## Full evaluation

Pending (see `PENDING`): the `ch17/thinker-talker` artifact with a recognizer that knows its voice,
and Chapter 14's full speech-in model on a LibriSpeech test-clean subset.
