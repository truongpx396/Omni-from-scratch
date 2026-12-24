# Chapter 03: readability report

Measured on 2026-12-24 against the FR-044/FR-045 rules with the provisional checker, a prototype
of `tools/readability.py` (task T032). Re-run with the official tool once it exists.

| Rule | Limit | Chapter 03 | Result |
|---|---|---|---|
| Average sentence length | ≤ 20 words | 9.1 words | pass |
| Longest sentence | ≤ 35 words | 24 words | pass |
| Prose cell before every code cell | all 16 code cells | 16 / 16 | pass |
| Abbreviations spelled out first | MHA, KV, GQA | all spelled out | pass |
| Code cell size | ≤ 40 lines | max 34 | pass |
| One-line docstring on every function | all | all | pass |
| "In one sentence" | ≤ 30 words | 19 words | pass |
| Everyday analogy | ≤ 3 sentences | 3 (library) | pass |
| Recap | exactly 5 bullets | 5 | pass |
| Banned words (simply, obviously, trivially) | none | none | pass |
| Tiny hand-checkable example first | review | 3 words × 2 numbers, worked on paper in section 2 | pass (review) |

Prose: 163 sentences in 32 markdown cells. `exercises.py` (8.4 words/sentence, longest 16) and
`solutions.py` (9.6, longest 20) also pass the prose and code rules. The section rules apply only
to `main.py`.
