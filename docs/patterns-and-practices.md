# Patterns and practices

These nine habits make training work. Each one has a reason, a way to do it, and pointers to the
chapter sections that show it.

## 1. Start tiny and overfit one batch

- **Why:** if a model cannot memorize eight examples, it has a bug. A big run will not fix it.
- **How:** train on one small batch until the loss is near zero. Only then scale up.
- **See it:** every training chapter has a `tests/test_overfit.py`, such as
  [Chapter 05's](https://github.com/truongpx396/Omni-from-scratch/blob/main/chapters/ch05_pretraining/tests/test_overfit.py). Chapter 04 checks that a fresh
  model's loss is near a fair guess before any training
  ([section 4](chapters/ch04_gpt.md#4-the-transformer-block)).

## 2. Test each part against a reference

- **Why:** machine learning bugs rarely crash. They make the model train a little worse.
- **How:** compare your layer with a trusted version, such as PyTorch's own, on the same input.
- **See it:** [Chapter 03, section 7](chapters/ch03_attention.md#7-test-against-a-reference),
  [Chapter 04, section 7](chapters/ch04_gpt.md#7-test-against-a-reference) (a match with the
  published weights of the generative pre-trained transformer (GPT) model GPT-2), and every chapter's
  `tests/test_reference.py`. Chapter 10 checks each kind of parallelism against one process
  ([sections 2 to 7](chapters/ch10_distributed.md)).

## 3. Change one thing at a time

- **Why:** if you change two things and the result moves, you cannot tell which one helped.
- **How:** run a baseline. Change one setting. Run again with the same seed. Compare.
- **See it:** [Chapter 06, section 9](chapters/ch06_modern_arch.md#9-test-drive-one-upgrade-at-a-time)
  adds one upgrade at a time to the same model, and
  [Chapter 09, section 8](chapters/ch09_scaling.md#8-small-experiments-you-can-trust) repeats
  small experiments across seeds.

## 4. Log everything

- **Why:** you cannot debug a curve you did not record.
- **How:** write every metric to `runs/<run>/log.jsonl`. Save the exact config next to every
  checkpoint.
- **See it:** [Chapter 05, section 5](chapters/ch05_pretraining.md#5-the-training-loop) builds the
  loop that does both, from [`omni/core/logging.py`](https://github.com/truongpx396/Omni-from-scratch/blob/main/omni/core/logging.py) and
  [`omni/core/checkpoint.py`](https://github.com/truongpx396/Omni-from-scratch/blob/main/omni/core/checkpoint.py).

## 5. Compare with known-good curves

- **Why:** a loss of 3.2 means nothing alone. It means a lot next to a reference run.
- **How:** plot your loss over the reference log in the chapter's `expected/` folder.
- **See it:** [Chapter 05, section 7](chapters/ch05_pretraining.md#7-reading-loss-curves) on
  reading loss curves, and each chapter's `expected/outputs.md`, such as
  [Chapter 05's](https://github.com/truongpx396/Omni-from-scratch/blob/main/chapters/ch05_pretraining/expected/outputs.md).

## 6. Budget compute before you train

- **Why:** a run that cannot finish in time is wasted money.
- **How:** estimate time, memory and cost first. Use `omni plan`, or the startup banner.
- **See it:** [Chapter 09, section 7](chapters/ch09_scaling.md#7-a-compute-planner) builds the
  planner in [`omni/core/estimate.py`](https://github.com/truongpx396/Omni-from-scratch/blob/main/omni/core/estimate.py); the
  [hardware and cost guide](hardware-and-cost.md) works through the speedrun tiers.

## 7. Write simple code first, then speed up what you measured

- **Why:** fast code that is wrong is worse than slow code that is right.
- **How:** write the readable version. Test it. Profile it. Then speed up only the slow part, and
  test that the fast version gives the same answer.
- **See it:** [Chapter 03, section 8](chapters/ch03_attention.md#8-the-efficient-version-measured)
  (looped, batched and fused attention), and
  [Chapter 08, section 1](chapters/ch08_efficiency.md#1-measure-first) through its
  [benchmark ladder](chapters/ch08_efficiency.md#12-the-benchmark-ladder).

## 8. Keep configs small and explicit

- **Why:** a setting hidden in code is a setting nobody can reproduce.
- **How:** put every setting in a small settings file. We use Tom's Obvious, Minimal Language
  (TOML). Unknown keys are errors, so typos fail fast.
- **See it:** [Chapter 00, section 6](chapters/ch00_setup.md#6-configs-and-overrides), the loader in
  [`omni/core/config.py`](https://github.com/truongpx396/Omni-from-scratch/blob/main/omni/core/config.py), and the speedrun tiers in
  [`speedrun/configs/`](https://github.com/truongpx396/Omni-from-scratch/blob/main/speedrun/configs), which differ only in their settings.

## 9. Version your data and checkpoints

- **Why:** "it worked last week" is useless if you cannot get last week's files back.
- **How:** give every dataset a card and every checkpoint a checksum. Record both in the run.
- **See it:** [Chapter 07, section 1](chapters/ch07_data.md#1-know-your-sources) on dataset cards,
  the [card template](https://github.com/truongpx396/Omni-from-scratch/blob/main/data/cards/_template.md), and
  [`artifacts/manifest.toml`](https://github.com/truongpx396/Omni-from-scratch/blob/main/artifacts/manifest.toml), which [Chapter 00](chapters/ch00_setup.md)
  uses to fetch boundary checkpoints.
