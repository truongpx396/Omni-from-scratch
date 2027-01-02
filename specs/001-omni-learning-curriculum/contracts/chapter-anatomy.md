# Contract: Chapter Anatomy

Every chapter folder MUST match this layout. `tools/check_chapters.py` enforces it (FR-006, FR-038).

```text
chapters/chNN_slug/
├── chapter.toml            # metadata (data-model §1)
├── main.py                 # SINGLE SOURCE (Jupytext percent format)
├── main.ipynb              # GENERATED: notebook, no outputs
├── README.md               # GENERATED: chapter page (GitHub + docs site)
├── summary.py              # GENERATED: cells tagged `summary`; last one defines main() (see below)
├── configs/
│   ├── smoke.toml          # < 10 min on laptop CPU
│   └── full.toml           # reference hardware run
├── exercises/exercises.py  # percent format (an .ipynb is generated)
├── solutions/solutions.py
├── tests/
│   ├── test_reference.py   # vs. reference implementations
│   ├── test_equivalence.py # efficient == simple (when applicable)
│   ├── test_overfit.py     # overfit one tiny batch (training chapters)
│   └── test_smoke.py       # runs `summary.py --config configs/smoke.toml` and main.py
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
4. **At a glance**: objectives, prerequisites, your time (reading + exercises), where it runs
   (smoke), the optional full run (24 GB GPU, free T4), tracks. The time rows are generated from
   `chapter.toml`
5. Concept sections. Each one follows: **Intuition → Tiny hand-checkable example → Minimal code →
   Test against reference → Efficient version → Measured comparison** (where an efficient
   version exists) (FR-007, FR-046)
6. **Expected output** block after every runnable step
7. **Good practices & common pitfalls**: table with symptom, cause, fix
8. **Scale-up path**: what changes at 10× and 100× size
9. **Recap**: exactly 5 one-sentence bullets (FR-044)
10. **Exercises**: links to `exercises/`
11. **Further reading**: ≥ 3 anchors into `docs/resources.md`
12. **Feedback**: link to the 4-question form (clarity, exercises, time, re-reading)

## `summary.py` entry point (research R3)

The last cell tagged `summary` MUST define `main(argv=None)` with a one-line docstring. It:

1. parses `--config PATH` (optional; default `configs/smoke.toml`) and `section.key=value` overrides
   with `omni.core.config.load_config`;
2. seeds everything from `run.seed`;
3. runs the chapter's end-to-end demo (non-training chapters) or training (training chapters) at
   the configured size, printing the same key lines as the chapter's Expected output;
4. may add chapter-specific flags (e.g., `--fit`, `--simulate`).

`tools/build_chapters.py` appends `if __name__ == "__main__": main()` to `summary.py` only. Do not put the guard in `main.py`: inside Jupyter, `__name__` is also `"__main__"`. The next teaching cell in `main.py` calls `main(["--config", "configs/smoke.toml"])` explicitly and shows its Expected output.

Non-training chapters use their config only for `run.seed` and the demo sizes read by `main()`.
Teaching cells in `main.py` may use their own small hand-checkable sizes, and a comment in the
config must say so.

## Cell tags

| Tag | Effect |
|---|---|
| `summary` | cell is included in `summary.py` |
| `export=omni/<path>.py` | cell code is appended to that library module (owner = this chapter) |
| `smoke-skip` | cell is skipped when executed under smoke tests (e.g., long downloads) |
| `gpu-only` | cell is skipped without CUDA; markdown explains the CPU alternative |

## Style and readability rules (FR-045; checked by `tools/check_chapters.py`)

**Scope:** chapter and appendix `main.py`, `exercises/exercises.py`, `solutions/solutions.py`,
README-only appendices, and `docs/*.md`. Tests and `tools/` are excluded. Code-cell rules apply only
to percent-format files. The section rules (one sentence + analogy, Recap) apply only to chapter and
appendix `main.py` files.

**Prose** = markdown cells (or markdown files), excluding code spans, fenced code, tables, math
blocks, and quoted output.

| Rule | Limit | Automated |
|---|---|---|
| Average sentence length | ≤ 20 words | yes |
| Longest sentence | ≤ 35 words | yes |
| Prose before code | every code cell directly preceded by a markdown cell | yes |
| Abbreviations | spelled out on first use: an all-caps token of 2+ letters (optionally plural, e.g. GPUs) must first appear as `Long Name (ABBR)`. Exact allow-list: GPU, CPU, AI, ML, API, RAM, GB, MB, OK, TODO. Roman numerals (Part III) and code spans are excluded, so identifiers never count | yes |
| Code cell size | ≤ 40 lines | yes |
| Code line width | ≤ 100 characters (code lines only; markdown tables in comments are exempt, so ruff's E501 is off for chapter sources) | yes |
| Functions | ≤ 50 lines, one-line docstring (including nested helper functions; dunder methods such as `__init__` are exempt) | yes |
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
