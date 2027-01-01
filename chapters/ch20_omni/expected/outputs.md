# ch20: expected outputs

Recorded on 2026-12-26 with PyTorch 2.16.0 on an Apple Silicon laptop CPU (shared with other work,
so times are high).

- **Exact:** parameter counts, shapes, the mixture-of-transformers check, the frozen language
  model check and the sampler's shares.
- **Close (±10 points):** the held-out scores.
- **Noisy:** times.

## Assembling the Thinker

```text
image: 79,712 connector parameters
audio: 110,912 connector parameters
video: 79,712 connector parameters
language model: 428,544 parameters
mixed batch: logits (4, 60, 512), loss 6.19
mixture of transformers equals the shared model at the start: True
parameters: shared 619,168, mixture 1,409,440
S2 trains 31% of the weights; language model unchanged: True
```

## Balancing the modalities (1,000 draws)

```text
{'text': '40.0%', 'image': '30.0%', 'audio': '20.0%', 'video': '10.0%'}
```

## Joint omni training: `python summary.py --config configs/smoke.toml`

A 2-layer, 128-wide Thinker with small image and audio encoders, all trained from scratch for
3,000 steps on chat text, shape scenes, spoken commands and audio-video clips. Scores are on 30
held-out examples per modality; speech is a word error rate (lower is better).

```text
trained in 149 s; steps per modality: {'text': 600, 'image': 900, 'audio': 600, 'video': 900}
{'text': 1.0, 'image': 0.77, 'speech_wer': 0.41, 'video': 0.74}
```

The notebook's own short run (600 steps) shows how much the length matters:

```text
steps per modality {'text': 120, 'image': 180, 'audio': 120, 'video': 180}; scores {'text': 0.1, 'image': 0.55, 'speech_wer': 0.98, 'video': 0.43}
```

## Full run

Pending (see `PENDING`): the full config starts from Chapter 15's model with reused encoders.
