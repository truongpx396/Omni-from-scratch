# ch14: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU (shared with other work,
so times are high).

- **Exact:** the STFT check, the mel values (equal to Whisper's published filterbank within
  2 × 10⁻⁹), frame counts, the CTC and word-error-rate hand examples, parameter counts.
- **Close (±3 points):** word error rates. Seed and machine change them a little.
- **Noisy:** times.

## Speech recognition from scratch: `python summary.py --config configs/smoke.toml`

An audio encoder (128 wide, 2 transformer layers, 25 frames per second) with a CTC character head,
trained for 300 steps on fresh tone speech.

```text
held-out word error rate 1.1%   (128 unseen utterances; loss 13.5 -> 0.002)
```

## Speech-in language model (chapter section 9)

The trained encoder, frozen, plus an audio connector (frame stacking to 12.5 tokens per second) and
a small language model, trained for 500 steps to transcribe spoken commands, with a 4-second window.

```text
held-out word error rate 0.0%   (32 unseen utterances; loss 5.68 -> 0.0005)
```

Without the fixed window (padding to the longest clip in each batch), the same model reached a low
training loss but never stopped writing at answer time: a word error rate above 100%.

## Full runs

Pending (see `PENDING`): a from-scratch recognizer on LibriSpeech `train-clean-100`, and a speech-in
model with the reused Whisper encoder. Word error rates on `dev-clean` and `test-clean` will be
recorded here.
