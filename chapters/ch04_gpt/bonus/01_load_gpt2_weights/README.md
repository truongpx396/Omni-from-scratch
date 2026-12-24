# Bonus 01: run OpenAI's GPT-2 in your own model (optional)

Your GPT has exactly GPT-2 small's shape. This bonus loads the real weights and lets it write.
It downloads about 500 MB once.

```bash
uv run python chapters/ch04_gpt/bonus/01_load_gpt2_weights/run_gpt2.py
```

It uses Hugging Face `transformers` only to download the weights and the original tokenizer. The
model that writes is yours, from `omni/nn/gpt.py`. The chapter test
`test_gpt2_logits_match_transformers` checks that both models give the same scores.
