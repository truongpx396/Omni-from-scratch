# Bonus 02: Dr. GRPO, DAPO and GSPO (optional)

Three 2025 fixes to GRPO, each a few lines on top of the chapter's `grpo_loss`:

- **Dr. GRPO** ("GRPO done right") removes two biases. Dividing by each answer's length makes long
  wrong answers cheap, so answers grow; divide by a fixed length instead. Dividing advantages by the
  group's standard deviation over-weights easy and hard questions; use the plain difference from the
  mean.
- **DAPO** clips the ratio asymmetrically (a higher upper bound keeps rare good tokens growing),
  drops groups where every answer scores the same, averages over all tokens in the batch, and
  penalizes answers that run past the length limit.
- **GSPO** computes one importance ratio per answer, the geometric mean of its token ratios, and
  clips that. It is steadier for long answers and for mixture-of-experts models. Exercise ch12.e3
  writes its loss.

Try each on the smoke run with the same seed and budget. Plot the mean answer length and the
accuracy over steps: Dr. GRPO should keep lengths flatter, and DAPO should waste fewer steps on
groups with nothing to learn.
