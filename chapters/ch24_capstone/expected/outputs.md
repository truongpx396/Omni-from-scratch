# ch24: expected outputs

Recorded on 2026-12-26 with PyTorch 2.16.0 on an Apple Silicon laptop CPU.

- **Exact:** the stage list, the `omni plan` estimate.
- **Close (±15 points):** the smoke tier's scores; a scaled-down run's scores are near zero.
- **Noisy:** times (the machine was shared with other work for the scaled-down run).

## The whole smoke tier: `omni speedrun --tier smoke`

Every stage at full smoke length, S0 to S6, in 4.1 minutes on a quiet machine (7.5 minutes while
the machine was busy). Target: under 30 minutes.

| Stage | Minutes | Final loss |
|---|---|---|
| S0 tokenizer | 0.0 | |
| S1 text | 0.5 | 3.82 |
| S2 align | 0.2 | 4.41 |
| S3 joint omni | 0.9 | 0.21 |
| S4 omni instructions | 0.4 | 0.45 |
| S5 Talker | 2.0 | 0.011 |
| S6 eval | 0.0 | |

```text
text:       ifeval_mini 0.85, safety_mini 0.70
vision:     vqa_mini 0.55
speech_in:  wer 0.38, spoken_instructions 0.40
speech_out: quality_proxy 0.90
omni:       avqa_mini 1.00
latency:    first token 0.6 ms, first audio 4.9 ms (laptop-cpu)
```

The first run scored a word error rate of 1.18: after S4's chat tuning, the Thinker no longer
answered S3's bare `transcribe:` prompt. S4 now includes transcripts in the chat format, and S6 asks
for them the same way.

## The page itself (`main.py`, every stage's steps × 0.2)

```text
finished in 2.3 minutes
  S1:   0.2 min, final loss 5.18
  S3:   0.3 min, final loss 0.57
  S5:   1.4 min, final loss 0.12
text: ifeval_mini 0.05, safety_mini 0.6; speech_out: quality_proxy 0.2; others near 0
```

## Planning the baseline tier: `omni plan`

```text
S1:   7.4 h, US$  2.96, 211M
S2:   1.4 h, US$  0.55, 211M
S3:   3.7 h, US$  1.48, 211M
S4:   1.8 h, US$  0.74, 211M
S5:   5.5 h, US$  2.22, 211M
baseline estimate: 19.9 h, US$7.95 (limits: 24 h or US$50)
```

## Reference runs

Pending (see `PENDING`): the baseline, pro and all-from-scratch runs on GPUs.
