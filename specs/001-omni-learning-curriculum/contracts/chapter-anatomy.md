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

1. `# Chapter NN: Title`, then a "What you will build" picture/diagram (Mermaid, shared color code)
2. **At a glance**: objectives, prerequisites, reading time, compute (smoke/full), tracks
3. Concept sections. Each one follows: **Intuition → Minimal code → Test against reference →
   Efficient version → Measured comparison** (where an efficient version exists)
4. **Expected output** block after every runnable step
5. **Good practices & common pitfalls**: table with symptom, cause, fix
6. **Scale-up path**: what changes at 10× and 100× size
7. **Exercises**: links to `exercises/`
8. **Further reading**: ≥ 3 anchors into `docs/resources.md`
9. **Feedback**: link to the 3-question form

## Cell tags

| Tag | Effect |
|---|---|
| `summary` | cell is included in `summary.py` |
| `export=omni/<path>.py` | cell code is appended to that library module (owner = this chapter) |
| `smoke-skip` | cell is skipped when executed under smoke tests (e.g., long downloads) |
| `gpu-only` | cell is skipped without CUDA; markdown explains the CPU alternative |

## Style rules (checked where automatable)

- Code cells ≤ 40 lines; functions ≤ 50 lines; no hidden global state.
- Every new term is bold on first use and present in `docs/glossary.md`.
- Every pretrained reused component is marked with a `> ♻️ Reused component:` callout + license.
- Speech-generation chapters include the responsible-use callout (FR-040).
