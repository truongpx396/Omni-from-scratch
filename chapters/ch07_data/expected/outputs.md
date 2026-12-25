# ch07: expected outputs

Recorded on 2026-12-25 with PyTorch 2.16.0 on an Apple Silicon laptop CPU, on the bundled 5 MB
FineWeb-Edu sample (1,023 documents) plus 6 planted bad documents.

- **Exact:** every count below, the mixer shares (fixed seed), packing and "packed equals unpacked".
- **Noisy:** timings. LSH stays several times faster than comparing all pairs.

## Filters (1,029 documents)

| Reason | Documents |
|---|---|
| passes | 1,015 |
| max_ellipsis_lines | 8 |
| max_symbol_ratio | 3 |
| min_alpha_fraction | 1 |
| max_dup_line_fraction | 1 (the planted spam) |
| min_words | 1 (the planted fragment) |

## Near duplicates on 400 documents

```text
same pairs: True [(0, 398), (1, 399)]
all pairs: 2.17 s   MinHash + LSH: 0.26 s
```

## Full cleaning report

```text
documents_in 1029, filters 14, exact_duplicates 2, near_duplicates 1, contaminated 1,
documents_out 1011
```

## Smoke run: `python summary.py --config configs/smoke.toml`

```text
kept 1011 of 1023 documents (removed 12)
```

The mixer draws `{'code': 0.2045, 'web': 0.6998, 'math': 0.0957}` for weights 0.2, 0.7 and 0.1.
