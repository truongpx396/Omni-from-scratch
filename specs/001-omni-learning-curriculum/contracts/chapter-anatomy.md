# Contract: Chapter Anatomy

Every chapter folder MUST match this layout. `tools/check_chapters.py` enforces it (FR-006, FR-038).

```text
chapters/chNN_slug/
├── chapter.toml            # metadata (data-model §1)
├── main.py                 # SINGLE SOURCE (Jupytext percent format)
├── main.ipynb              # GENERATED: notebook, no outputs
├── README.md               # GENERATED: chapter page (GitHub + docs site)
├── summary.py              # GENERATED: cells tagged `summary`, runnable end to end
├── configs/
│   ├── smoke.toml          # < 10 min on laptop CPU
│   └── full.toml           # reference hardware run
├── exercises/exercises.py  # percent format (an .ipynb is generated)
├── solutions/solutions.py
├── tests/
│   ├── test_reference.py   # vs. reference implementations
│   ├── test_equivalence.py # efficient == simple (when applicable)
│   ├── test_overfit.py     # overfit one tiny batch (training chapters)
│   └── test_smoke.py       # runs summary.py with smoke.toml
├── expected/
│   ├── reference_log.jsonl # full-run curve (or PENDING file with owner)
│   └── outputs.md          # expected-output snippets referenced by main.py
└── bonus/                  # optional; numbered folders `01_topic/` each with README.md
```

Chapters without training (e.g., ch00) may omit `configs/full.toml`, `test_overfit.py`, and
`reference_log.jsonl`. They declare this with `compute.full = "none"`.

## Required sections inside `main.py` (as markdown cells, in order)

1. `# Chapter NN: Title`
2. **In one sentence** (≤ 30 words) + **Everyday analogy** (≤ 3 sentences) (FR-044)
3. "What you will build" picture/diagram (Mermaid, shared color code)
4. **At a glance**: objectives, prerequisites, reading time, compute (smoke/full), tracks
5. Concept sections. Each one follows: **Intuition → Tiny hand-checkable example → Minimal code →
   Test against reference → Efficient version → Measured comparison** (where an efficient
   version exists) (FR-007, FR-046)
6. **Expected output** block after every runnable step
7. **Good practices & common pitfalls**: table with symptom, cause, fix
8. **Scale-up path**: what changes at 10× and 100× size
9. **Recap**: exactly 5 one-sentence bullets (FR-044)
10. **Exercises**: links to `exercises/`
11. **Further reading**: ≥ 3 anchors into `docs/resources.md`
12. **Feedback**: link to the 3-question form

## Cell tags

| Tag | Effect |
|---|---|
| `summary` | cell is included in `summary.py` |
| `export=omni/<path>.py` | cell code is appended to that library module (owner = this chapter) |
| `smoke-skip` | cell is skipped when executed under smoke tests (e.g., long downloads) |
| `gpu-only` | cell is skipped without CUDA; markdown explains the CPU alternative |

## Style and readability rules (FR-045; checked by `tools/check_chapters.py`)

Prose = markdown cells, excluding code spans, fenced code, tables, math blocks, and quoted
output.

| Rule | Limit | Automated |
|---|---|---|
| Average sentence length | ≤ 20 words | yes |
| Longest sentence | ≤ 35 words | yes |
| Prose before code | every code cell directly preceded by a markdown cell | yes |
| Abbreviations | spelled out on first use: an all-caps token of 2+ letters must first appear as `Long Name (ABBR)` (allow-list: GPU, CPU, AI, ML, API, RAM, PyTorch identifiers) | yes |
| Code cell size | ≤ 40 lines | yes |
| Functions | ≤ 50 lines, one-line docstring | yes |
| One sentence + analogy | present, ≤ 30 words / ≤ 3 sentences | yes |
| Recap | exactly 5 bullets | yes |
| New terms | bold on first use and present in `docs/glossary.md` | yes |
| Tiny example first | each concept section has a hand-checkable example | review |
| Voice | "you", present tense, active voice, no "simply"/"obviously"/"trivially" | partly (banned-word list) |

Other rules:
- No hidden global state.
- Every pretrained reused component is marked with a `> ♻️ Reused component:` callout + license.
- Speech-generation chapters include the responsible-use callout (FR-040).
- Chapter 03 (`chapters/ch03_attention/`) is the pilot chapter and the reference for tone and
  depth (FR-048).
