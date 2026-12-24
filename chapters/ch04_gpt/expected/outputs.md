# ch04: expected outputs

Recorded on 2026-12-24 with Python 3.12 and PyTorch 2.16.0 on an Apple Silicon laptop CPU.

- **Exact:** the embedding sum, the layer-norm values, the parameter counts (GPT-2 small:
  124,439,808), "parameters match the formula: True", and the temperature probabilities.
- **Close:** the starting loss (near ln(100) = 4.605).
- **Random or machine-dependent:** generated ids and text, and timings.

## Smoke run: `python summary.py --config configs/smoke.toml`

```text
parameters: 136,960   training FLOPs per token: 884,736
sample: TheZZay�nner�cess L pro<|image|>
```

## GPT-2 compatibility (`uv run pytest chapters/ch04_gpt -m net`)

With GPT-2 small's weights loaded, our logits match Hugging Face `transformers` within 1.4e-4.
The logits are about 100 in size, so this is 32-bit rounding. The test allows 1e-3.
