# Patterns and practices

These nine habits make training work. Each one has a reason, a way to do it, and a pointer to a
chapter that shows it. Pointers marked "coming" link to chapters that are not written yet.

## 1. Start tiny and overfit one batch

- **Why:** if a model cannot memorize eight examples, it has a bug. A big run will not fix it.
- **How:** train on one small batch until the loss is near zero. Only then scale up.
- **See it:** Chapter 05, `tests/test_overfit.py` (coming).

## 2. Test each part against a reference

- **Why:** machine learning bugs rarely crash. They make the model train a little worse.
- **How:** compare your layer with a trusted version, such as PyTorch's own, on the same input.
- **See it:** Chapter 03, section 7, and `tests/test_reference.py`.

## 3. Change one thing at a time

- **Why:** if you change two things and the result moves, you cannot tell which one helped.
- **How:** run a baseline. Change one setting. Run again with the same seed. Compare.
- **See it:** Chapter 06 ablation tables (coming).

## 4. Log everything

- **Why:** you cannot debug a curve you did not record.
- **How:** write every metric to `runs/<run>/log.jsonl`. Save the exact config next to every
  checkpoint.
- **See it:** `omni/core/logging.py` and `omni/core/checkpoint.py`.

## 5. Compare with known-good curves

- **Why:** a loss of 3.2 means nothing alone. It means a lot next to a reference run.
- **How:** plot your loss over the reference log in the chapter's `expected/` folder.
- **See it:** Chapter 05, `expected/reference_log.jsonl` (coming).

## 6. Budget compute before you train

- **Why:** a run that cannot finish in time is wasted money.
- **How:** estimate time, memory and cost first. Use `omni plan`, or the startup banner.
- **See it:** `omni/core/estimate.py` and Chapter 09 (coming).

## 7. Write simple code first, then speed up what you measured

- **Why:** fast code that is wrong is worse than slow code that is right.
- **How:** write the readable version. Test it. Profile it. Then speed up only the slow part, and
  test that the fast version gives the same answer.
- **See it:** Chapter 03, sections 6 and 8 (looped, batched, and fused attention).

## 8. Keep configs small and explicit

- **Why:** a setting hidden in code is a setting nobody can reproduce.
- **How:** put every setting in a small settings file. We use Tom's Obvious, Minimal Language
  (TOML). Unknown keys are errors, so typos fail fast.
- **See it:** `omni/core/config.py` and `chapters/ch03_attention/configs/smoke.toml`.

## 9. Version your data and checkpoints

- **Why:** "it worked last week" is useless if you cannot get last week's files back.
- **How:** give every dataset a card and every checkpoint a checksum. Record both in the run.
- **See it:** `data/cards/_template.md` and `artifacts/manifest.toml`.
