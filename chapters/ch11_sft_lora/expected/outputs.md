# ch11: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU (shared with other jobs).

- **Exact:** the chat template round trip; a fresh adapter changes nothing; merged equals separate;
  the low-rank fit errors.
- **Close (±10 points):** instruction-following scores (60 held-out instructions, 10 per kind).
- **Noisy:** times.

## Smoke run: `python summary.py --config configs/smoke.toml`

Chapter 06's smoke model (128 wide, 2 layers, trained on web text) fine-tuned for 600 steps on
conversations made by `task:ifeval-mini`:

```text
instruction-following score: base 0% -> fine-tuned 88%      (about 25 s)
by kind: capitals 100%, repeat 100%, reverse 30%, quotes 100%, first 100%, last 100%
```

The base model writes "- Some of the future of the future of …" to every instruction and never
stops. Reversing three words is the hardest kind for a 2-layer model.

## LoRA, same data and steps (`configs/lora_smoke.toml`, learning rate 0.02)

| Way to fine-tune | Weights trained | Score |
|---|---|---|
| LoRA, attention only (r = 8) | 2.3% | 82% |
| LoRA, all linear layers (r = 8) | 5.6% | 83% |
| Full fine-tuning (learning rate 0.001) | 100% | 88% |

LoRA needs about 20 times the full fine-tuning rate here; 0.01 reaches only 35% to 45%, and 0.03
diverges (15%).

## Full run

Pending (see `PENDING`): Chapter 06's full model fine-tuned on SmolTalk. The instruction-following
score before and after will be recorded here.
