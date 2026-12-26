# Bonus 01: add your own language (the second-language add-on)

The speedrun trains an English assistant. Adding a language touches four parts, in this order:

1. **Tokenizer:** learn extra merges on the new language *on top of* the existing ones, so every
   existing token id keeps its meaning and the trained embeddings stay valid. Only the special
   tokens move (they sit after the merges); copy their embedding rows across. `main.py` here does
   exactly this and checks it.
2. **Text data:** a web corpus in the language (Spanish: FineWeb-2, card `fineweb2-es`), mixed
   with English so the model keeps it (start around 30% new language).
3. **Speech data:** read speech with transcripts (Spanish: Multilingual LibriSpeech, card `mls-es`,
   CC BY 4.0; Common Voice, card `commonvoice-es`, CC0 but behind terms of use). Speech output
   needs a built-in voice for the language; never clone a real speaker.
4. **Evaluation:** per-language scores. Translate the instruction-following and safety prompts, and
   report each language separately; an average hides a weak language.

## The Spanish worked example

- `data/samples/text/spanish_sample.txt`: 120 short Spanish sentences written for this course (CC0)
  for the smoke run.
- `speedrun/configs/spanish_smoke.toml`: the smoke tier with the tokenizer trained on English and
  Spanish text, and Spanish in the text mixture of stage S1.
- `speedrun/configs/spanish.toml`: the baseline tier with FineWeb-2 Spanish and MLS Spanish.

Run the recipe, then the speedrun:

```bash
uv run python chapters/ch24_capstone/bonus/01_add_your_own_language/main.py
omni speedrun --config speedrun/configs/spanish_smoke.toml --run-id spanish-smoke
```

The Spanish report card of the reference run goes in `expected/` (see `expected/PENDING`).
