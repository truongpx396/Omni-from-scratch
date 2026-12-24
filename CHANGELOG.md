# Changelog

All notable changes to the curriculum, its code, and its environment are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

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
