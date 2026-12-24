# Chapter 03: readability report

Measured on 2026-12-24 with the official tool:
`python tools/readability.py chapters/ch03_attention --report` (rules: FR-044–FR-046).

| File | Sentences | Average words | Longest | Code / markdown cells | Result |
|---|---|---|---|---|---|
| `main.py` | 163 | 9.2 | 24 | 16 / 32 | pass |
| `exercises/exercises.py` | 21 | 8.4 | 16 | 5 / 6 | pass |
| `solutions/solutions.py` | 14 | 9.6 | 20 | 5 / 6 | pass |

All rules pass:
- sentence length (limits: 20 words on average, 35 at most);
- prose before every code cell;
- abbreviations spelled out first (MHA, KV, GQA);
- code cells ≤ 40 lines and code lines ≤ 100 characters;
- one-line docstrings;
- "In one sentence" (19 words) and the everyday analogy (3 sentences);
- a 5-bullet Recap;
- no banned words.

The tiny hand-checkable example (3 words × 2 numbers, section 2) is checked by review.
