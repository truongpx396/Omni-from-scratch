# Bonus 01: compare with tiktoken (optional)

tiktoken is OpenAI's fast tokenizer library. Comparing with it shows how close your tokenizer is
to a production one. This bonus uses a third-party library on purpose, only for comparison.

```bash
uv run --with tiktoken python bonus/01_compare_with_tiktoken/compare.py
```

What to look for:

- Both tokenizers split text into similar chunks, because both use a GPT-4-style pattern.
- tiktoken's `cl100k_base` has about 100,000 tokens, so it compresses English better than a
  4,096-token tokenizer.
- tiktoken is much faster, because it is written in Rust. The algorithm is the same.
