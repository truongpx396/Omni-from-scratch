# Changelog

All notable changes to the curriculum, its code, and its environment are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **Free cloud GPUs:** every chapter page links to Colab and Kaggle, and every generated notebook
  starts with a cell that fetches the course there (it does nothing on a learner's own machine).
  The cloud setup guide has current free-tier terms and how to keep long runs across sessions.
  `t4-16gb` joins the hardware table, so `omni plan` can plan a free session.
- **Weekly GPU check:** `.github/workflows/gpu-smoke.yml` runs the new GPU-only tests
  (`tests/gpu/`) and every chapter's smoke tests on Kaggle's free T4, through
  `tools/kaggle_gpu_smoke.py`. It skips when the Kaggle secrets are not set.
- **Long jobs continue after a stop:**
  - `omni train --resume auto` continues from the run's last checkpoint, or starts fresh.
  - `train.save_every` saves checkpoints between evaluations.
  - The pretrain stages reuse a finished tokenizer and token shards.
  - Chapter 09 sweeps keep finished points, and each point has its own checkpoints.
  - `omni bench` and Chapter 08's summary keep finished rows.
  - `omni data clean` keeps finished steps; `omni data fineweb-sample` skips a finished download.
  - Saved work is reused only when its settings match. `--fresh` starts over.

### Fixed

- bf16 counted as fast on GPUs that only emulate it, such as the free T4:
  `torch.cuda.is_bf16_supported()` returns True there. Fast bf16 now needs compute capability 8.0
  or newer, so Chapter 08's benchmark leaves bf16 off on a T4.
- Checkpoints are saved atomically, so a run killed while saving keeps its previous checkpoint.

- **Part I chapters 06–09 (release R2, except Chapter 10):** 06 (modern architecture), 07 (data
  at scale), 08 (efficiency on one GPU) and 09 (scaling laws), each with tests, exercises,
  solutions, configs, expected outputs and bonus notes.
- Library modules generated from these chapters: `omni/nn/modern/` (RoPE, RMSNorm, SwiGLU,
  QK-norm, grouped-query and latent attention, mixture-of-experts, KV cache, `ModernGPT`),
  `omni/train/stages/pretrain_modern.py`, `omni/data/pipeline/` (streaming, quality filters,
  exact and MinHash deduplication, decontamination, mixing, packing, shards),
  `omni/data/prefetch.py`, `omni/train/precision.py`, `omni/train/optim/` (Muon + AdamW in one
  optimizer, optimizer builder), `omni/train/hooks.py` (`hooks_from_config`),
  `omni/bench/harness.py` (efficiency ladder), `omni/scaling/` (sweeps, power-law fits, planner).
- Commands: `omni train pretrain-modern`, `omni data clean`, `omni bench`, `omni plan`.
- `omni train` passes Chapter 08's hooks (precision, compile, optimizer) and a CUDA device, when
  available, to stages that accept them. Both pretrain stages take an optional `device`.
- Config fields `optim.fused` and a `[sweep]` section (`widths`, `tokens_per_param`, `head_dim`,
  `predict_factor`).
- 29 new glossary terms.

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
