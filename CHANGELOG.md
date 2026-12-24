# Changelog

All notable changes to the curriculum, its code, and its environment are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **Part 0 and Part I up to Chapter 05 (release R1):** chapters 00 (setup), 01 (autograd), 02
  (tokenization), 04 (GPT) and 05 (pretraining), each with tests, exercises, solutions, configs
  and expected outputs. The pilot chapter 03 is closed: it uses the shared config loader and the
  generated `omni/nn/attention.py`.
- Library modules generated from chapters: `omni/autograd/`, `omni/tokenizers/bpe.py`,
  `omni/nn/gpt.py`, `omni/nn/sampling.py`, `omni/data/prepare_text.py`, `omni/data/text.py`,
  `omni/train/schedules.py`, `omni/train/loop.py` (with `TrainHooks`), `omni/train/stages/pretrain.py`.
- Commands: `omni tok-train`, `omni chat`, `omni data fineweb-sample`, and `omni train pretrain`.
- Appendices A (PyTorch primer), B (math), C (references by chapter), D (troubleshooting by
  chapter), F (glossary); setup guides for Linux, macOS, Windows and cloud notebooks; style guide.
- Bundled 5 MB FineWeb-Edu sample (ODC-By) with its dataset card.
- Config paths are relative to the repository root (`cfg.resolve()`); new fields `data.max_bytes`,
  `data.tokenizer`, `data.val_fraction`, `eval.iters`.
- `check_chapters.py` also checks readability of `docs/*.md` and README-only appendices.

### Fixed

- The tokenizer's split pattern dropped underscores; it now keeps every character.
- The pretrain stage sizes the model to the tokenizer's real vocabulary, and decoding an unknown id
  gives "�" instead of crashing.
- Headings in `docs/resources.md` no longer produce different anchors on GitHub and the docs site.

- Core library (`omni/core`): typed TOML configs with overrides and validation, seeding, device
  capabilities, JSONL run logging, safetensors checkpoints with exact resume, artifact download
  with checksums and mirrors, time/memory/cost estimates, report-card validation.
- `omni` command line: `doctor`, `fetch`, `train` (stage registry); later commands name their
  chapter.
- Chapter tooling: `build_chapters.py` (single source → notebook, README, summary, library),
  `check_chapters.py` (anatomy, ownership, licenses, readability, targets), `readability.py`,
  `new_chapter.py` with a pilot-derived template, `check_links.py`.
- Handbooks: roadmap, how to use, patterns and practices, glossary, troubleshooting, hardware and
  cost, diagram style, targets registry. Registries: learning tracks, reused components, dataset
  card template.
- Library module `omni/nn/attention.py`, generated from the pilot chapter.
- Project setup: `pyproject.toml` with locked dependencies (`uv.lock`), CI on Linux, macOS and
  Windows, docs site config, monthly link and maintenance checks.
- Pilot chapter 03 (Attention from scratch) with tests, exercises and solutions.
- Specification, plan, and task list in `specs/001-omni-learning-curriculum/`.
