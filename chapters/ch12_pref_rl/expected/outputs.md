# ch12: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU (shared with other jobs).

- **Exact:** the checker and reward examples; the reward-hacking example; rollouts with and without
  the key-value cache.
- **Close (±8 points):** accuracies (200 held-out problems). Reinforcement learning on a model this
  small is noisy: see the seeds below.
- **Noisy:** times.

## The chapter, seed 0

Chapter 11's smoke model, warmed up for 300 steps on made-up problems (`configs/sft_smoke.toml`),
then each method from that same start:

| Model | Greedy accuracy | Sampled accuracy (temperature 1) |
|---|---|---|
| Warm-up (fine-tuning only) | 56% | 32% |
| DPO, plain | 20% | 18% |
| DPO with fine-tuning loss on the chosen answers (`nll_weight = 1`) | 49% | 35% |
| GRPO, 120 steps (`configs/smoke.toml`) | 64% | 45% |

Plain DPO lowers the chosen answers' log-probability (−4.4 against the reference) as well as the
rejected ones; with the fine-tuning term it stays level (+0.0). An earlier run with on-policy pairs
only (no answer-key fallback) gave 29% / 26% and 57% / 40%: DPO with the term stays within a few
points of the warm-up either way. The KL to the reference after GRPO stays below 0.07. Repeated
GRPO runs on the same machine varied by about 5 points (sampled 40% to 45%).

## Smoke run: `python summary.py --config configs/smoke.toml`

```text
greedy accuracy 56% -> 64%; sampled accuracy 32% -> 40%      (120 steps, about 45 s)
```

## Seeds

GRPO for 80 steps after different warm-ups (same settings otherwise):

| Warm-up start, seed | Before (greedy / sampled) | After GRPO |
|---|---|---|
| Chapter 11's model, seed 0 | 56% / 32% | 60% / 38% |
| Chapter 11's model, seed 1 | 36% / 27% | 51% / 42% |
| Chapter 06's base model, seed 0 | 64% / 46% | 84% / 62% |
| Chapter 06's base model, seed 1 | 63% / 48% | 62% / 60% |
| Chapter 06's base model, seed 2 | 59% / 44% | 70% / 52% |

Sampled accuracy, which GRPO optimizes directly, rose every time. A warm-up of 600 steps with a
decaying learning rate already reaches 96% / 68%; GRPO then has nothing to add (87% / 72%).

## Full run

Pending (see `PENDING`): GSM8K's real problems, from Chapter 11's SmolTalk model. The GSM8K test
accuracy before and after will be recorded here.
