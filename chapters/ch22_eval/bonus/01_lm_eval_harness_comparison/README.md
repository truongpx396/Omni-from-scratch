# Bonus 01: compare with lm-evaluation-harness (optional)

Published text scores usually come from EleutherAI's lm-evaluation-harness. To compare a model of
yours with them, run both harnesses and report both numbers, each labeled.

1. Export a checkpoint to a format the harness can load (a Hugging Face `transformers` model with a
   custom modeling file, or the harness's `--model` API wrapper that calls `omni chat`'s loader).
2. Run one task both ways, for example ARC-Easy, with the same number of few-shot examples.
3. Compare the prompt templates and the normalization of the two harnesses. Differences of several
   points from formatting alone are common; write down which settings you used.

Our harness exists to teach how scores are made; lm-evaluation-harness exists so that everyone uses
the same settings. Use ours to learn and debug, and theirs to compare with papers.
