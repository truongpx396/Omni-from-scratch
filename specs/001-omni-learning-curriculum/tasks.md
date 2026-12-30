---

description: "Task list for the Omni-from-Scratch learning curriculum"
---

# Tasks: Omni-from-Scratch Learning Curriculum

**Input**: Design documents from `/specs/001-omni-learning-curriculum/`

**Prerequisites**: [plan.md](./plan.md), [spec.md](./spec.md), [research.md](./research.md),
[data-model.md](./data-model.md), [contracts/](./contracts/), [quickstart.md](./quickstart.md)

**Tests**: REQUIRED. Constitution Principle IV (NON-NEGOTIABLE) and FR-006 mandate four test kinds
per chapter: reference, equivalence (when an efficient variant exists), overfit-one-batch
(training chapters), and smoke run. Within each chapter, write the tests first and make sure they
fail before you write `main.py`.

**Organization**: tasks are grouped by user story. Chapter-to-story mapping:

| Story | Chapters |
|---|---|
| US1 | ch00–ch05 + appendices A, B, D, F |
| US2 | ch06–ch09 |
| US3 | ch13–ch15 |
| US4 | ch16–ch18 |
| US6 | ch11–ch12 |
| US7 | ch22–ch23 |
| US8 | ch10 + appendices E, G |
| US5 | ch19–ch21, ch24 + speedrun + leaderboard + Spanish recipe |
| US9 | contributor experience |

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an incomplete task)
- **[Story]**: user story from spec.md (US1…US9)

## Conventions used by every chapter task

- Chapter folder layout, required `main.py` sections, cell tags (`summary`,
  `export=omni/<path>.py`, `smoke-skip`, `gpu-only`), and style rules:
  [contracts/chapter-anatomy.md](./contracts/chapter-anatomy.md).
- Each concept follows **Intuition → Minimal code → Test against reference → Efficient version →
  Measured comparison**.
- Configs follow [contracts/config-schema.md](./contracts/config-schema.md).
- `chapter.toml` follows [data-model.md §1](./data-model.md). The constraints are quoted in T025.
- "Exports" lists the library modules a chapter writes through `export=` cells. That chapter is
  the module's sole owner. Later chapters change earlier behavior only through hooks with no-op
  defaults (research R3, "Extension points"), never by editing an earlier chapter's module.
- Training hooks: every `omni/train/stages/*.py` from ch11 onward builds its hooks with
  `hooks_from_config(config)` (ch08). The ch10 configs and the speedrun wrap them with
  `distributed_hooks(config, …)`.
- `summary.py` entry point: the last `summary` cell defines `main(argv=None)`, which reads
  `--config` + overrides via `omni.core.config` ([chapter-anatomy.md](./contracts/chapter-anatomy.md)).
- **Chapter Definition of Done** (constitution, Workflow section):
  - `python tools/build_chapters.py --check chNN` and `python tools/check_chapters.py` pass;
  - `uv run pytest chapters/chNN_*/tests` passes on CPU;
  - `expected/outputs.md` is filled in;
  - `expected/reference_log.jsonl` is published, or a `PENDING` file names the owner;
  - a CHANGELOG entry is added;
  - this chapter's rows in `docs/targets.md` hold measured values (FR-049);
  - `last_verified` is set.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: repository skeleton, environment, CI, docs site

- [X] T001 Create the top-level directory skeleton from plan.md, with `.gitkeep` files: `chapters/`, `appendix/`, `omni/{cli,core,autograd,tokenizers,nn/modern,data/pipeline,data/multimodal,train/optim,train/stages,train/distributed,scaling,vision,audio,video,imagegen,omni_model,eval/tasks,infer/static,speedrun,bench}/`, `speedrun/configs/`, `artifacts/`, `data/cards/`, `data/samples/{text,images,audio,video}/`, `docs/`, `leaderboard/entries/`, `dev/`, `templates/chapter/`, `tools/`, `tests/{core,cli,tools,speedrun,fixtures}/`, `setup/`, `curriculum/`, `.github/workflows/`
- [X] T002 Create `pyproject.toml`:
  - Python `>=3.12,<3.13`; package `omni`; console script `omni = "omni.cli.main:main"`.
  - Dependency groups per research R2: core = torch (>=2.14, lock latest stable; 2.16.0 verified), numpy, tomli-w; data = pyarrow, huggingface_hub; audio-io = soundfile; vision-io = pillow, av; serve = fastapi, uvicorn, websockets; docs = zensical, jupytext; dev = pytest, ruff, jsonschema, transformers, jupytext; practitioner = transformers, peft, trl.
  - pytest markers `smoke`, `gpu`, `multigpu`, `slow`, `net`; ruff config with line length 100.
  - Then run `uv lock` to produce `uv.lock`.
- [X] T003 [P] Create `.gitignore` (`runs/`, `.ipynb_checkpoints/`, `*.safetensors` except under `tests/fixtures/`, `__pycache__/`, `.venv/`), `.python-version` (`3.12`), `.editorconfig`
- [X] T004 [P] Create `LICENSE` (Apache-2.0 for code). Add a "Licensing" section to `README.md` stating curriculum prose is CC BY 4.0 and data/component licenses live in dataset cards and `omni/components.toml`
- [X] T005 [P] Create the `README.md` skeleton:
  - project pitch and "Who this is for" by persona (Beginner, Practitioner, Researcher, Contributor);
  - tracks table (Laptop, Single-GPU, Scale-up, Practitioner fast path);
  - rasbt-style TOC table "Chapter | Main notebook | Summary script | All code" for ch00–ch24 + appendices A–G (links may 404 until built);
  - links to `docs/resources.md`, `LEADERBOARD.md`, `CONTRIBUTING.md`.
- [X] T006 [P] Create `CHANGELOG.md` (Keep a Changelog format) and `dev/LOG.md` with the required entry format: date, question, change, result (numbers), decision
- [X] T007 [P] Create `zensical.toml` (Material-compatible keys):
  - site name; nav: Home `docs/index.md`, How to use, Chapters (generated `chapters/*/README.md`), Appendices, Handbooks (patterns, glossary, troubleshooting, hardware & cost, diagram style), Resources `docs/resources.md`, Leaderboard;
  - Mermaid enabled; search enabled.
- [X] T008 [P] Create `.github/workflows/ci.yml`:
  - triggers: push and pull_request;
  - matrix: `ubuntu-latest`, `macos-latest`, `windows-latest`;
  - steps: setup uv + Python 3.12 → `uv sync --group dev --group data` → `uv run ruff check .` → `uv run python tools/build_chapters.py --check` → `uv run python tools/check_chapters.py` → `uv run pytest -m "not gpu and not multigpu and not net"`.
- [X] T009 [P] Create the remaining workflows:
  - `.github/workflows/docs.yml`: build with `zensical build` and deploy to GitHub Pages on main.
  - `.github/workflows/links.yml`: monthly cron running `tools/check_links.py`.
  - `.github/workflows/gpu-nightly.yml`: `workflow_dispatch` + nightly schedule on a `self-hosted, gpu` runner, running `pytest -m "gpu"`.
  - `.github/workflows/maintenance.yml`: monthly cron that (1) runs `uv lock --upgrade` and the CPU test suite on a branch, opening a PR if green and an issue if red; (2) runs `tools/check_chapters.py --staleness-only` and opens an issue listing chapters whose `last_verified` is over 6 months old (SC-011).
- [X] T010 [P] Create `.pre-commit-config.yaml` with ruff (lint + format) and a local hook running `python tools/build_chapters.py --check`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: core library, CLI skeleton, chapter tooling, registries, and handbooks that every
chapter depends on.

**⚠️ CRITICAL**: no chapter work can begin until this phase is complete. **One exception (FR-048):** the pilot chapter 03 may be *drafted* (T045–T047) before Phase 2 to set the style. It is *closed* (T048–T050) only after T030–T032 exist, and T033 derives the template from the drafted pilot.

### Tests for foundational components (write first)

- [X] T011 [P] Write `tests/core/test_config.py`:
  - unknown key → error with "did you mean";
  - `extends` resolves one level only (two levels → error);
  - CLI override `section.key=value` is type-checked;
  - mixture weights must "sum to 1.0 ± 1e-6";
  - `n_heads % n_kv_heads == 0` and `d_model % n_heads == 0` are enforced;
  - `reused:*` values must exist in `omni/components.toml`, and any `reused:*` in an `all_from_scratch` config is an error;
  - `precision.dtype = "fp8"` requires `run.tier` in {pro, custom};
  - `run.seed` is required.
- [X] T012 [P] Write `tests/core/test_checkpoint.py`: safetensors save/load round trip; `config.resolved.toml` written next to each checkpoint; resuming a 20-step CPU run from step 10 gives identical loss at step 20 compared to an uninterrupted run
- [X] T013 [P] Write `tests/core/test_artifacts.py` (uses a `file://` fixture manifest in `tests/fixtures/artifacts/`): SHA-256 verification; mismatch → exit code 1 with retry/mirror hint; partial download resumes; mirror fallback; refuses non-safetensors weight files
- [X] T014 [P] Write `tests/core/test_report.py`:
  - report cards validate against `omni/core/schemas/report-card.schema.json`;
  - "`tier = baseline` requires `wall_clock_hours ≤ 24` or `cost_usd ≤ 50`" and "`tier = pro` requires `≤ 8` or `≤ 300`" are enforced;
  - missing `config_sha`/`git_commit` is rejected.
- [X] T015 [P] Write `tests/tools/test_build_chapters.py` against the fixture chapter `tests/fixtures/chapters/ch99_demo/`. It checks that the renderer generates `main.ipynb` (no outputs), `README.md`, `summary.py` (only `summary`-tagged cells, runnable), and library modules from `export=` cells (with the GENERATED header), and that `--check` exits 3 when any generated file is edited by hand
- [X] T016 [P] Write `tests/tools/test_check_chapters.py`, verifying the checker reports each violation with a message naming the missing part:
  - missing anatomy file;
  - module exported by two chapters ("no module may be written by two chapters");
  - import of a module owned by a later chapter;
  - fewer than 3 references;
  - `last_verified` older than 6 months → status `stale`;
  - a `reused_components` id not in {vision_encoder, audio_encoder, speech_codec};
  - exercises lacking "≥ 1 warmup and ≥ 1 core";
  - `boundary_in` id not in `artifacts/manifest.toml`.
- [X] T017 [P] Write `tests/tools/test_readability.py` using fixture markdown in `tests/fixtures/readability/`, verifying the checker:
  - computes average sentence length (must be "≤ 20 words") and flags any sentence "longer than 35 words", ignoring code spans, fenced code, tables, math blocks, and quoted output;
  - flags a code cell not directly preceded by a markdown cell;
  - flags an all-caps abbreviation (2+ letters, optionally plural) not first written as `Long Name (ABBR)`, honoring exactly the allow-list GPU, CPU, AI, ML, API, RAM, GB, MB, OK, TODO from contracts/chapter-anatomy.md;
  - applies prose rules to `main.py`, `exercises/exercises.py`, `solutions/solutions.py`, README-only appendices, and `docs/*.md`, applies code-cell rules only to percent-format files, and skips `tests/` and `tools/`;
  - flags a nested helper function without a docstring (dunder methods such as `__init__` are exempt), and a code line longer than 100 characters;
  - flags a missing "In one sentence" (≤ 30 words) or analogy (≤ 3 sentences), a "Recap" with other than exactly 5 bullets, a code cell over 40 lines, a function without a one-line docstring, and the banned words "simply", "obviously", "trivially";
  - prints per-chapter metrics (avg/max sentence length, violations with cell numbers).
- [X] T018 [P] Write `tests/cli/test_cli.py`:
  - `omni --help` lists every subcommand from contracts/cli.md;
  - exit codes 0/1/2/3/4 behave as specified;
  - the startup banner prints hardware, config path, seed, and estimate;
  - `omni doctor` exits 0 on CPU.

### Core library (hand-written, not generated)

- [X] T019 Implement `omni/core/config.py`:
  - dataclasses for sections `run`, `data`, `model`, `vision`, `audio`, `video`, `talker`, `imagegen`, `train`, `optim`, `precision`, `parallel`, `eval`, `log`, per contracts/config-schema.md;
  - `load_config(path, overrides)` using `tomllib`; one-level `extends`; typed `section.key=value` overrides;
  - all validation rules from T011;
  - `save_resolved(config, dir)`; `config_sha()` = SHA-256 of the canonical resolved TOML.
- [X] T020 [P] Implement `omni/core/seed.py` (seed python/numpy/torch, deterministic flags with documented caveats) and `omni/core/device.py`:
  - `auto` → cuda/mps/cpu;
  - capability flags `bf16`, `fp8` (H100+), `compile_supported` (False on Windows → eager fallback with warning), `flash_sdpa`.
- [X] T021 [P] Implement `omni/core/logging.py`: JSONL logger to `runs/<run_id>/log.jsonl` plus a concise console line every `log.every_steps`; optional wandb backend that is imported lazily only when `log.backend = "wandb"`
- [X] T022 [P] Implement `omni/core/checkpoint.py`: save/load model + optimizer + scheduler + step + RNG states as safetensors + `state.pt`-free JSON metadata; `--resume PATH`; writes `config.resolved.toml`
- [X] T023 [P] Implement `omni/core/artifacts.py` and an empty `artifacts/manifest.toml` with a commented example per contracts/artifact-manifest.md:
  - parse the manifest; `fetch(id, dest=None, mirror=None)` into `~/.cache/omni/<id>/`;
  - resumable download, SHA-256 verify, mirror fallback;
  - "Weights are stored as `safetensors` only".
- [X] T024 [P] Implement `omni/core/estimate.py`:
  - parameter count and FLOPs per token (6·N training, 2·N inference, plus attention term);
  - hardware table (laptop-cpu, rtx4090-24gb, a10g-24gb, l4-24gb, a100-80gb, h100-80gb) with peak bf16 TFLOPs, memory, hourly price;
  - `estimate(config, hardware) → {minutes, memory_gb, cost_usd}`.
- [X] T025 Implement `omni/core/report.py` + copy `contracts/report-card.schema.json` to `omni/core/schemas/report-card.schema.json`:
  - `build_report(run_dir)` and `validate_report(path)` using jsonschema;
  - enforce the tier limits quoted in T014.
- [X] T026 Implement `omni/cli/main.py`:
  - subcommand registry (doctor, fetch, data, tok-train, train, eval, bench, chat, serve, quantize, plan, speedrun, submit); unimplemented ones print "available from Chapter NN";
  - exit codes 0 ok / 1 runtime / 2 usage-config / 3 failed check / 4 resource;
  - startup banner (hardware, config path, seed, estimate);
  - a CUDA/MPS OOM handler that prints the ordered memory-saving checklist: smaller batch → grad accumulation → gradient checkpointing → lower precision → smaller model.
- [X] T027 [P] Implement `omni/cli/doctor.py`: report Python, PyTorch, accelerator, free RAM and disk, and the recommended track (laptop / single_gpu / scale_up) from `curriculum/tracks.toml`
- [X] T028 [P] Implement `omni/cli/fetch.py` (wraps `omni.core.artifacts.fetch`, flags `--dest`, `--mirror`)
- [X] T029 Implement the stage registry `omni/train/stages/__init__.py` (discovers `omni/train/stages/<stage>.py` modules exposing `run(config)`) and `omni/cli/train.py`, which dispatches `omni train <stage> --config … overrides --resume`. Unknown stage → exit 2, listing available stages and the chapter that adds each

### Chapter tooling

- [X] T030 Implement `tools/build_chapters.py` per research R3:
  - parse `chapters/*/main.py` and `chapters/*/exercises/exercises.py` with jupytext (percent format);
  - write `main.ipynb` and `exercises/exercises.ipynb` (no outputs), `README.md` (markdown + code blocks), and `summary.py` (only cells tagged `summary`, with a header naming the source, then the appended line `if __name__ == "__main__": main()`);
  - append cells tagged `export=omni/<path>.py` in order to that module, with the header "GENERATED from chapters/<chapter>/main.py: edit the chapter source";
  - support `--check` (in-memory regenerate, diff, exit 3, print the diff) and an optional list of chapter ids.
- [X] T031 Implement `tools/check_chapters.py`, which validates:
  - (a) anatomy per contracts/chapter-anatomy.md, allowing omissions when `compute.full = "none"`;
  - (b) `chapter.toml`:
    - "`id` `chNN` or appendix `appX`; unique; matches folder prefix";
    - "`title` ≤ 60 chars";
    - "`objectives` 3–6 items, each starts with a verb";
    - "`prerequisites` each must have smaller `order`";
    - "`tracks` must define all 4 tracks";
    - "`compute.smoke` minutes < 10 on `laptop-cpu`";
    - "`references` ≥ 3 for concept chapters" (anchors must exist in `docs/resources.md`);
    - "`last_verified` ≤ 6 months old for `published`";
  - (c) module ownership and import order;
  - (d) `reused_components` ⊆ registry;
  - (e) dataset cards: "NC licenses flagged `noncommercial = true` and never default", "`alternative` required if gated or NC", "`smoke_sample` … ≤ 20 MB total for all samples";
  - (f) exercises "each chapter has ≥ 1 warmup and ≥ 1 core";
  - (g) every `boundary_in` id exists in the manifest;
  - (h) speech chapters (ch16–ch18, ch23) contain the responsible-use callout;
  - (j) the last `summary` cell of `main.py` defines `main(argv=None)` with a docstring, and `main.py` itself contains no `if __name__ == "__main__"` guard;
  - (k) chapters with `status = verified` or `published` have no `pending` rows in `docs/targets.md`;
  - (l) `--staleness-only` mode reports only `last_verified` freshness (used by maintenance.yml);
  - each failure names the chapter and the missing part; exit 3 on failure.
- [X] T032 Implement `tools/readability.py` (pure Python, no extra dependency) with the rules tested in T017, exposing `check(path) -> list[Violation]` for a chapter, appendix, or `docs/*.md` file (scope per contracts/chapter-anatomy.md), and a `--report` mode that prints metrics. Start from the provisional prototype used for the pilot (`chapters/ch03_attention/expected/readability.md` lists its rules). Call it from `tools/check_chapters.py` as check (i); any violation exits 3 (FR-045, SC-013)
- [X] T033 [P] Create the chapter scaffold in `templates/chapter/`: all anatomy files, derived from the drafted pilot `chapters/ch03_attention/`: `main.py` pre-filled with the 12 required section headings from contracts/chapter-anatomy.md, the pilot's prose-before-code cell pattern, a `summary` cell with the `main(argv=None)` entry point, the 4-question feedback link, sample tagged cells, a Mermaid diagram using the shared palette, and placeholder pitfalls/scale-up tables. Implement `tools/new_chapter.py <id> <slug>`, which copies it to `chapters/<id>_<slug>/` and fills `chapter.toml`
- [X] T034 [P] Implement `tools/check_links.py`: HEAD/GET each URL in `docs/resources.md`, report failures, and update the `checked` dates
- [X] T035 Create the fixture chapter `tests/fixtures/chapters/ch99_demo/` (minimal valid chapter, used by T015/T016) and make T011–T018 pass

### Registries and handbooks

- [X] T036 [P] Create `curriculum/tracks.toml` with the 4 tracks (fields `id`, `title`, `audience`, `hardware`, `capstone_tier`, `expected_hours`):
  - laptop → capstone `smoke`;
  - single_gpu → `baseline`;
  - scale_up → `pro`;
  - practitioner → `none`.
- [X] T037 [P] Create `omni/components.toml` with exactly three entries (`vision_encoder` = SigLIP2-base, `audio_encoder` = Whisper-base-class encoder, `speech_codec` = Mimi), each with `name`, `version`, `source_url`, `license` (set to `"TO-VERIFY"`; resolved in T185), and `from_scratch_alternative` (`ch13/vit-tiny`, `ch14/audio-enc`, `ch16/rvq-codec`)
- [X] T038 [P] Create `data/cards/_template.md` (TOML front matter: `id`, `modality`, `source_url`, `license`, `noncommercial`, `size`, `languages`, `alternative`, `smoke_sample`, `processing`) and `data/samples/README.md` stating "≤ 20 MB total"
- [X] T039 [P] Write `docs/index.md` and `docs/how-to-use.md`: personas, the 4 tracks with chapter lists (derived from `chapter.toml`), the chapter anatomy walkthrough, how to read Expected output blocks, how to get help (Discussions, troubleshooting)
- [X] T040 [P] Write `docs/diagram-style.md`: Mermaid `classDef` palette with green = raw data, teal = stored/tokenized data, blue = processing step, yellow = model/training step, orange = RL/reward, red = loss, grey = checkpoint, purple = output/eval; a copy-paste snippet; one example diagram
- [X] T041 [P] Write `docs/patterns-and-practices.md` with the 9 FR-034 practices, each with "why", "how", and a code pointer placeholder: start tiny and overfit one batch; test each component against a reference; change one thing at a time; log everything; compare to known-good curves; budget compute before training; simple first, then optimize measured bottlenecks; small explicit configs; version data and checkpoints
- [X] T042 [P] Write `docs/glossary.md` (initial terms: token, embedding, logits, loss, gradient, optimizer, learning rate, batch, epoch, checkpoint, smoke run, full run, boundary artifact), `docs/troubleshooting.md` (divergence checklist: lr, precision, normalization, data; the OOM ordered switches; MPS/Windows differences), and a `docs/hardware-and-cost.md` skeleton
- [X] T043 [P] Write the one-page learner roadmap `docs/roadmap.md` (FR-047): a Mermaid "zero → pro" map of Parts 0–V and appendices using the shared palette; for each chapter, one plain-words line on what it gives you, plus study hours and hardware (laptop / 24 GB GPU / multi-GPU); the 4 tracks as highlighted paths; link it first from `README.md` and `docs/index.md`. It must pass `tools/readability.py`
- [X] T044 [P] Create the target registry `docs/targets.md` (FR-049): one row per "documented" value in spec acceptance scenarios, with columns story, scenario, metric, owner chapter, value (`pending`), source run, date. The 16 rows are: US1-S3 ch05 validation-loss target; US2-IT ch08 technique table ranges; US2-S2 ch08 throughput factor; US2-S3 ch09 prediction tolerance; US3-S1 ch13 VQA score; US3-S2 ch14 WER range; US4-S1 ch16 reconstruction quality + bitrate; US4-S2 ch17 first-audio latency; US4-S3 ch18 interruption response time; US5-IT ch24 time + cost (per tier); US6-S2 ch12 GSM8K-mini margin; US6-S3 ch21 text-regression tolerance; US7-S2 ch23 memory factor + quality tolerance; US8-IT ch10 scaling efficiency; US8-S1 ch10 distributed throughput factor; US8-S3 appendix G fine-tune time

**Checkpoint**: `uv run pytest tests/` passes; CI green on 3 OSes; `python tools/new_chapter.py ch00 setup` produces a chapter that fails `check_chapters` only on unfilled content.

---

## Phase 3: User Story 1 — From zero to a working text language model (Priority: P1) 🎯 MVP

**Goal**: a beginner with Python only builds and trains a tiny GPT from scratch and chats with it.

**Independent Test**: quickstart V2. Smoke runs for ch01, ch02, and ch05 each finish in < 10 min on a laptop CPU; the tokenizer round-trips; ch05 loss decreases; `omni chat` replies.

### Pilot chapter 03: Attention from scratch (do this first; FR-048)

> Chapter 03 is built before ch00–ch02 because it needs no data or earlier chapter. It becomes
> the reference for tone, depth, and structure. Its library export `omni/nn/attention.py` is used
> by ch04 later, exactly as if built in order.
>
> **Status 2026-12-24:** pilot drafted ahead of Phase 2. T045–T047 are done and 17 tests pass.
> Exercises, solutions, `chapter.toml`, smoke config and expected outputs exist. Views were rendered
> with jupytext, and readability passes the provisional checker. T048 and T049 close once the
> official `tools/build_chapters.py` (T030), `tools/check_chapters.py` (T031) and
> `tools/readability.py` (T032) re-verify the chapter. Until then, `tests/conftest.py` builds
> `omni.nn.attention` in memory from the export cells.

- [x] T045 [P] [US1] Write `chapters/ch03_attention/tests/test_reference.py`:
  - causal multi-head attention matches `F.scaled_dot_product_attention(is_causal=True)` within 1e-5;
  - it matches `nn.MultiheadAttention` with copied weights;
  - a future-token leakage test (perturbing token t+1 does not change output t).
- [x] T046 [P] [US1] Write `chapters/ch03_attention/tests/test_equivalence.py` (looped heads == batched heads) and `tests/test_smoke.py`
- [x] T047 [US1] Write `chapters/ch03_attention/main.py` with all 12 required sections:
  - "In one sentence" + everyday analogy (a library lookup); "What you will build" diagram;
  - a tiny hand-checkable example first (3 tokens, 2 dimensions, numbers you can verify on paper);
  - attention as soft lookup; dot-product scores; softmax and scaling by √d;
  - single head; causal mask; dropout; multi-head (looped, then batched);
  - complexity O(T²); pitfalls (mask dtype, -inf vs large negative in fp16);
  - export `omni/nn/attention.py`; 5-bullet Recap.
- [X] T048 [US1] Write `chapters/ch03_attention/chapter.toml`, `configs/smoke.toml`, exercises (warmup: visualize an attention map; core: implement sliding-window masking; stretch: ALiBi bias) + solutions; fill expected outputs. After T019 exists, switch the pilot's `main()` from `tomllib` to `omni.core.config.load_config`. Replace `tests/conftest.py`'s in-memory export with the generated `omni/nn/attention.py`. Render and verify with T030–T031
- [X] T049 [US1] Run `tools/readability.py --report chapters/ch03_attention` and revise until it passes. Save the metrics in `chapters/ch03_attention/expected/readability.md`
- [X] T050 [US1] Re-check `templates/chapter/` against the finished pilot after T049 and sync any differences (section wording, cell patterns, test layout). Write `docs/style-guide.md` with 5 before/after rewrites taken from the pilot (long sentence → short; jargon → defined term; code-first → prose-first)

### Chapter 00: Setup

- [X] T051 [P] [US1] Write `chapters/ch00_setup/tests/test_smoke.py`: running `summary.py` with `configs/smoke.toml` calls `omni doctor`, prints the recommended track, and completes in < 2 min
- [X] T052 [US1] Write `chapters/ch00_setup/main.py` + `chapter.toml` (`compute.full = "none"`):
  - pick a track; install with uv on Linux/macOS/Windows; free cloud notebooks;
  - run `omni doctor`; first smoke run;
  - how chapters are structured (anatomy tour); how to read configs and override them.
  - Write the linked guides `setup/README.md`, `setup/linux.md`, `setup/macos.md`, `setup/windows.md`, `setup/cloud-notebooks.md`.
- [X] T053 [US1] Write `chapters/ch00_setup/exercises/exercises.py` (warmup: run doctor and record the output; core: override a config value from the CLI), `solutions/solutions.py`, and `configs/smoke.toml`; render and verify

### Chapter 01: Tensors, autograd and the training loop

- [X] T054 [P] [US1] Write `chapters/ch01_autograd/tests/test_reference.py`: scalar `Value` gradients match `torch.autograd` on 50 random expressions (+, *, pow, tanh, exp, relu) within 1e-6; the tiny MLP built on `Value` gives the same gradients as the equivalent torch MLP
- [X] T055 [P] [US1] Write `chapters/ch01_autograd/tests/test_overfit.py` (torch MLP reaches loss < 0.01 on 8 samples within 500 steps) and `tests/test_smoke.py`
- [X] T056 [US1] Write `chapters/ch01_autograd/main.py`:
  - tensors, shapes, and broadcasting;
  - a micrograd-style `Value` with topological-sort backward (export `omni/autograd/value.py`); neurons/layers/MLP on `Value` (export `omni/autograd/nn.py`);
  - from scalars to tensors (the same MLP in torch);
  - anatomy of a training loop; debugging habits: shape asserts, overfit one batch, gradient check, loss-at-init sanity check (−ln(1/C));
  - pitfalls table; scale-up box.
- [X] T057 [US1] Write `chapters/ch01_autograd/chapter.toml`, `configs/smoke.toml`, `configs/full.toml` (full = MNIST-like tiny MLP on CPU < 15 min), and `exercises/exercises.py` (warmup: add a `sigmoid` op; core: implement softmax + cross-entropy backward; stretch: a numerical gradient checker) + `solutions/solutions.py`; fill `expected/outputs.md`; render and verify

### Chapter 02: Text data and tokenization

- [X] T058 [P] [US1] Write `chapters/ch02_tokenization/tests/test_reference.py`:
  - encode→decode round trip is exact on ASCII, accented text, CJK, emoji, and random bytes;
  - merges learned on a fixed 10 KB text match a hand-checked golden list;
  - special tokens `<|bos|>`, `<|eos|>`, `<|image|>`, `<|audio|>`, `<|video|>`, `<|im_start|>`, `<|im_end|>` are never split.
- [X] T059 [P] [US1] Write `chapters/ch02_tokenization/tests/test_equivalence.py` (incremental pair-count BPE training produces the same merges as the naive version) and `tests/test_smoke.py`
- [X] T060 [P] [US1] Add the bundled sample `data/samples/text/fineweb_edu_sample.txt` (~5 MB, from FineWeb-Edu) and `data/cards/fineweb-edu.md` (license, source, size, processing)
- [X] T061 [US1] Write `chapters/ch02_tokenization/main.py`:
  - characters → Unicode → UTF-8 bytes; why subwords;
  - naive BPE training, then efficient incremental training;
  - regex pre-tokenization (GPT-4-style split pattern);
  - special and modality placeholder tokens reserved for later chapters;
  - save/load `tokenizer.json` (export `omni/tokenizers/bpe.py`);
  - measuring compression (bytes/token) and the effect of vocabulary size; multilingual efficiency note.
- [X] T062 [US1] Implement `omni/cli/tok_train.py` (`omni tok-train --config`), registered in `omni/cli/main.py`
- [X] T063 [US1] Write `chapters/ch02_tokenization/chapter.toml`, `configs/smoke.toml` (4k vocab on 1 MB) and `full.toml` (32k vocab on 1 GB of FineWeb-Edu), exercises (warmup: count tokens per word; core: add a new special token safely; stretch: a byte-fallback analysis) + solutions, and bonus `bonus/01_compare_with_tiktoken/` and `bonus/02_multilingual_efficiency/`; fill expected outputs; add artifact `ch02/tokenizer-32k` to `artifacts/manifest.toml`; render and verify

### Chapter 04: A GPT model from scratch

- [X] T064 [P] [US1] Write `chapters/ch04_gpt/tests/test_reference.py`:
  - the parameter-count formula equals `sum(p.numel())` for 3 configs;
  - FLOPs-per-token formula sanity check;
  - with GPT-2 small weights loaded, logits match `transformers` `GPT2LMHeadModel` within 1e-3, i.e. float32 rounding on logits of size ~100 (`@pytest.mark.net`).
- [X] T065 [P] [US1] Write `chapters/ch04_gpt/tests/test_smoke.py` (forward/generate on a random tiny config; top-k/top-p sampling respects k/p)
- [X] T066 [US1] Write `chapters/ch04_gpt/main.py`:
  - token + position embeddings; LayerNorm; GELU MLP; pre-norm transformer block; GPT model; weight tying;
  - counting params and FLOPs;
  - generation with greedy, temperature, top-k, and top-p (export `omni/nn/gpt.py`, `omni/nn/sampling.py`);
  - bonus `bonus/01_load_gpt2_weights/`.
- [X] T067 [US1] Write `chapters/ch04_gpt/chapter.toml`, `configs/smoke.toml`, exercises (warmup: change n_layers and recount params; core: implement repetition penalty; stretch: estimate memory for 1B params) + solutions; fill expected outputs; render and verify

### Chapter 05: Pretraining a tiny language model

- [X] T068 [P] [US1] Write `chapters/ch05_pretraining/tests/test_overfit.py` (tiny GPT memorizes 1 batch to loss < 0.05) and `tests/test_reference.py` (cosine and WSD schedule values at key steps match hand-computed values; validation loss computation equals per-token mean)
- [X] T069 [P] [US1] Write `chapters/ch05_pretraining/tests/test_equivalence.py` (resumed run equals an uninterrupted run, via omni.core.checkpoint) and `tests/test_smoke.py` (smoke config < 10 min CPU; loss decreases ≥ 30%)
- [X] T070 [US1] Write `chapters/ch05_pretraining/main.py`:
  - prepare token shards (export `omni/data/prepare_text.py`); memory-mapped data loader (export `omni/data/text.py`);
  - cross-entropy loss; AdamW; LR schedules cosine and WSD (export `omni/train/schedules.py`);
  - the training loop with grad clipping, eval, checkpointing, resume, and JSONL logs (export `omni/train/loop.py`). Signature: `train(model, data, config, hooks=TrainHooks())`. `TrainHooks` is a dataclass with no-op defaults: `wrap_model` = identity, `build_optimizer` = AdamW, `autocast` = null context, `compile_model` = identity, `on_step` = no-op. Add a test that the defaults reproduce the plain loop exactly. The pretrain stage (export `omni/train/stages/pretrain.py`) accepts optional hooks;
  - sampling during training; reading loss curves; comparing to the reference log.
- [X] T071 [US1] Implement `omni/cli/chat.py` (text-only terminal chat: `--ckpt`, temperature, top-p, streaming tokens) and the minimal `omni/cli/data.py` recipe `fineweb-sample` (download N shards → tokenize → shard), both registered in `omni/cli/main.py`
- [X] T072 [US1] Write `chapters/ch05_pretraining/chapter.toml`, `configs/smoke.toml` (2-layer d=128 on the 5 MB sample, < 10 min CPU) and `configs/full.toml` (~30M params, ~600M tokens on one 24 GB GPU, ≤ 3 h), exercises (warmup: change the LR and observe; core: implement gradient accumulation; stretch: an early-stopping rule) + solutions, and bonus `bonus/01_pretrain_on_cpu_overnight/`
- [ ] T073 [US1] (PENDING: needs a 24 GB GPU; see chapters/ch05_pretraining/expected/PENDING) Run the ch05 full config on the reference GPU. Save `chapters/ch05_pretraining/expected/reference_log.jsonl` and sample generations in `expected/outputs.md`; publish artifact `ch05/base-tiny` to the manifest with SHA-256; log the run in `dev/LOG.md`

### Appendices for US1

- [X] T074 [P] [US1] Write `appendix/A_pytorch_primer/main.py` (tensors, autograd, nn.Module, DataLoader, devices, saving) following the chapter anatomy with a smoke test in `appendix/A_pytorch_primer/tests/test_smoke.py`
- [X] T075 [P] [US1] Write `appendix/B_math/README.md`: plain-language refresher on vectors/matrices, dot products, softmax, log-likelihood and cross-entropy, gradients and the chain rule, and probability basics, each with a 5-line PyTorch example
- [X] T076 [P] [US1] Write `appendix/D_troubleshooting/README.md` (links and extends `docs/troubleshooting.md` with per-chapter FAQ sections for ch00–ch05) and `appendix/F_glossary/README.md` (renders `docs/glossary.md`, adding all terms introduced in ch00–ch05)
- [X] T077 [P] [US1] Write `appendix/C_references/README.md` (FR-036): `docs/resources.md` regrouped by chapter (for each chapter, its ≥ 3 cited anchors plus 1–2 "go deeper" links), and a short note on how to judge a resource (license, maintenance, reproducibility). It must pass `tools/readability.py`
- [X] T078 [US1] Update the `README.md` TOC links for ch00–ch05 and appendices A, B, D, F; run quickstart V1 + V2 and record the results in `dev/LOG.md`

**Checkpoint**: US1 is complete. This is the MVP release (R1).

---

## Phase 4: User Story 2 — Build a modern, efficient backbone (Priority: P1)

**Goal**: modernize the GPT, learn data pipelines, measure efficiency (≥ 3×), and predict scaling.

**Independent Test**: quickstart V4 (efficiency table ≥ 3× at equal-or-better loss) and V5 (10× prediction within 5%).

### Chapter 06: Modern architecture

- [X] T079 [P] [US2] Write `chapters/ch06_modern_arch/tests/test_reference.py`:
  - RoPE rotation matches the hand-computed complex-number formulation and preserves norms;
  - RMSNorm matches `torch.nn.RMSNorm`;
  - SwiGLU matches its formula;
  - GQA with `n_kv_heads == n_heads` equals MHA;
  - MLA output shape and the compressed KV cache size formula;
  - MoE top-k routing selects the k largest logits, and the load-balance loss matches the formula;
  - QK-norm;
  - the full modern model's logits match a `transformers` Llama config of the same size with mapped random weights (`@pytest.mark.net`).
- [X] T080 [P] [US2] Write `chapters/ch06_modern_arch/tests/test_equivalence.py` (KV-cache incremental decode == full forward logits for 32 steps; MoE with 1 expert == dense SwiGLU), `tests/test_overfit.py`, and `tests/test_smoke.py`
- [X] T081 [US2] Write `chapters/ch06_modern_arch/main.py`. Starting from ch04's GPT, it upgrades one step at a time, each with a measured mini-ablation (loss after N steps, tokens/s, memory):
  - RoPE (export `omni/nn/modern/rope.py`); RMSNorm (`omni/nn/modern/rmsnorm.py`); SwiGLU (`omni/nn/modern/swiglu.py`);
  - GQA (`omni/nn/modern/gqa.py`); MLA (`omni/nn/modern/mla.py`); QK-norm (`omni/nn/modern/qknorm.py`);
  - MoE with router and load balancing (`omni/nn/modern/moe.py`); KV cache (`omni/nn/modern/kvcache.py`);
  - the assembled `gpt_modern` model (`omni/nn/modern/model.py`).
- [X] T082 [US2] Write `chapters/ch06_modern_arch/chapter.toml`, `configs/smoke.toml` and `configs/full.toml` (~60M dense, same budget as ch05 for a fair comparison), exercises (warmup: plot RoPE frequencies; core: implement sliding-window + GQA; stretch: shared-expert MoE) + solutions, and bonus `bonus/01_load_qwen3_weights/`, `bonus/02_mla_deep_dive/`
- [ ] T083 [US2] Run the ch06 full config. Save the reference log and an ablation table in `chapters/ch06_modern_arch/expected/`; publish artifact `ch06/modern-base`; log in `dev/LOG.md`
  - *Pending (GPU):* `chapters/ch06_modern_arch/expected/PENDING` names the owner and command. The CPU ablation table is in `expected/outputs.md`.

### Chapter 07: Data at scale

- [X] T084 [P] [US2] Write `chapters/ch07_data/tests/test_reference.py`:
  - exact dedup via hashing removes identical docs;
  - MinHash-LSH near-dedup flags pairs with Jaccard ≥ 0.8 on fixtures;
  - heuristic quality filters (length, symbol ratio, repetition) on labeled fixtures;
  - n-gram decontamination flags overlap with an eval fixture;
  - the mixture sampler hits target proportions within ±1% over 100k draws.
- [X] T085 [P] [US2] Write `chapters/ch07_data/tests/test_equivalence.py` (packed sequences with document masks give the same per-document loss as unpacked; no cross-document attention) and `tests/test_smoke.py`
- [X] T086 [US2] Write `chapters/ch07_data/main.py`:
  - sourcing and licenses (dataset cards); streaming download (export `omni/data/pipeline/download.py`);
  - quality filters (`omni/data/pipeline/filters.py`); exact + MinHash dedup (`omni/data/pipeline/dedup.py`); decontamination (`omni/data/pipeline/decontam.py`);
  - mixing ratios (`omni/data/pipeline/mix.py`); packing with document masks (`omni/data/pipeline/pack.py`); sharding (`omni/data/pipeline/shards.py`);
  - a pipeline report of what was removed and why; a preview of multimodal pairing (image-text, audio-text, interleaved).
- [X] T087 [US2] Extend `omni/cli/data.py` with the general recipe runner (`omni data <recipe> --config`) using the ch07 pipeline. Add the recipe config `chapters/ch07_data/configs/fineweb_edu_1b.toml`
- [X] T088 [US2] Write `chapters/ch07_data/chapter.toml`, `configs/smoke.toml` (5 MB sample) and `full.toml` (1B-token cleaned FineWeb-Edu), exercises (warmup: add a filter; core: tune the dedup threshold and measure; stretch: a domain-mixing experiment) + solutions, bonus `bonus/01_quality_classifier_from_scratch/` and `bonus/02_datatrove_comparison/` (labeled comparison), and dataset cards in `data/cards/`; publish artifact `ch07/fineweb-edu-clean-1b`
  - *Done, except publishing `ch07/fineweb-edu-clean-1b`:* the 1B cleaning run is pending (`chapters/ch07_data/expected/PENDING`). The bundled sample's card already exists (`data/cards/fineweb-edu.md`).

### Chapter 08: Efficiency on one GPU

- [X] T089 [P] [US2] Write `chapters/ch08_efficiency/tests/test_equivalence.py`:
  - *Note:* bf16 rounding keeps about 3 significant digits, so the bf16 attention check uses 3e-2; the fp32 check uses 1e-5. bf16 vs fp32 loss differs by 0.02% (mean of the last 10 steps).
  - bf16 autocast loss within 1% of fp32 after 50 steps;
  - SDPA == naive attention within 1e-3 (bf16);
  - `torch.compile` == eager within 1e-4;
  - gradient checkpointing gives identical gradients;
  - fused AdamW == unfused.
- [X] T090 [P] [US2] Write `chapters/ch08_efficiency/tests/test_reference.py` (Muon Newton–Schulz orthogonalization yields singular values in [0.7, 1.3]; muon+adamw parameter grouping puts 2-D hidden weights in Muon and embeddings/norms/heads in AdamW; MFU formula), plus `tests/test_overfit.py` and `tests/test_smoke.py` (CPU benchmark harness runs 5 steps)
  - *Note:* the Newton–Schulz polynomial (3.4445, −4.7750, 2.0315) settles singular values in about [0.68, 1.13] by design, so the test checks [0.65, 1.2].
- [X] T091 [US2] Write `chapters/ch08_efficiency/main.py`:
  - profile first (torch.profiler, reading traces, MFU);
  - mixed precision bf16 (export `omni/train/precision.py`); fused attention via SDPA; `torch.compile`; gradient checkpointing and accumulation;
  - fused AdamW; Muon (export `omni/train/optim/muon.py`, `omni/train/optim/build.py`);
  - plugging it all into ch05's loop through `TrainHooks` (no edits to ch05 modules): export `omni/train/hooks.py` with `hooks_from_config(config)`, which builds `autocast`, `compile_model`, and `build_optimizer` from `precision.*` and `optim.*`. Stage modules from ch11 onward call it;
  - data-loader overlap; the benchmark harness (export `omni/bench/harness.py`) producing a cumulative table vs. the ch05 naive baseline.
- [X] T092 [US2] Implement `omni/cli/bench.py` (`omni bench <technique|all> --config --steps`), registered in `omni/cli/main.py`
- [X] T093 [US2] Write `chapters/ch08_efficiency/chapter.toml`, `configs/smoke.toml` and `full.toml`, exercises (warmup: measure the batch-size vs. throughput curve; core: find and fix a data-loader bottleneck; stretch: tune Muon LR) + solutions, and bonus `bonus/01_triton_fused_rmsnorm/` (gpu-only cells), `bonus/02_fp8_on_h100/` (labeled third-party kernel path), `bonus/03_memory_anatomy/`
- [ ] T094 [US2] Run `omni bench all` on the reference 24 GB GPU and save `chapters/ch08_efficiency/expected/bench_table.md` showing ≥ 3× cumulative throughput at equal-or-better validation loss (SC-006); log in `dev/LOG.md`
  - *Pending (GPU):* `chapters/ch08_efficiency/expected/PENDING`. The CPU ladder is in `expected/outputs.md` (1.32x at best on a laptop CPU, where bf16 is skipped).

### Chapter 09: Scaling laws and experiment design

- [X] T095 [P] [US2] Write `chapters/ch09_scaling/tests/test_reference.py` (power-law fit recovers known parameters from synthetic data within 2%; Chinchilla-style compute-optimal N/D formula; planner outputs for a fixed budget) and `tests/test_smoke.py` (3-point sweep on CPU)
- [X] T096 [US2] Write `chapters/ch09_scaling/main.py`:
  - why small runs predict big ones; designing a sweep (export `omni/scaling/sweep.py`); fitting loss vs. compute (export `omni/scaling/laws.py`);
  - compute budgeting and the planner (export `omni/scaling/planner.py`);
  - small-scale ablation design (one change at a time, seeds, ranges); hyperparameter transfer intuition.
- [X] T097 [US2] Implement `omni/cli/plan.py` (`omni plan --gpu --hours|--usd` → model size, tokens, time, cost, using `omni/core/estimate.py` and `omni/scaling/planner.py`)
- [X] T098 [US2] Write `chapters/ch09_scaling/chapter.toml`, `configs/smoke.toml`, `configs/sweep.toml` (5 model sizes), exercises (warmup: read a scaling plot; core: fit your own sweep; stretch: data-constrained scaling) + solutions, and bonus `bonus/01_mup_hparam_transfer/`. Run the sweep and the 10× validation run; save `expected/prediction.md` showing error ≤ 5% (SC-007)
  - *Done on a laptop CPU:* 5-point sweep, 10x check, error 0.2% (`chapters/ch09_scaling/expected/prediction.md`). The GPU sweep with `configs/full.toml` is pending (`expected/PENDING`).

**Checkpoint**: US2 is complete (release R2, minus ch10, which ships with US8).

---

## Phase 5: User Story 3 — Teach the model to see and hear (Priority: P2)

**Goal**: tiny VLM, speech-in model, and audio-visual QA, each startable from `ch06/modern-base`.

**Independent Test**: quickstart V3 + V6 (first part). `omni fetch ch06/modern-base` → the ch13 smoke run works standalone; the ch14 speech question is answered with WER in range.

### Chapter 13: Vision — images as tokens

- [X] T099 [P] [US3] Write `chapters/ch13_vision/tests/test_reference.py`:
  - patchify/unpatchify round trip is exact;
  - ViT-tiny forward shapes and CLS/mean pooling;
  - pixel-shuffle 2×2 compression equals a reshape-based reference;
  - image placeholder expansion puts the right number of visual tokens and attention mask;
  - the reused SigLIP2 wrapper outputs the expected feature dims (`@pytest.mark.net`).
- [X] T100 [P] [US3] Write `chapters/ch13_vision/tests/test_overfit.py` (VLM memorizes 4 image-question-answer triples) and `tests/test_smoke.py`
- [X] T101 [P] [US3] Add `data/samples/images/` (50 small openly licensed images with captions/QA in `data/samples/images/annotations.jsonl`) and dataset cards `data/cards/finevision-sub.md` and `data/cards/captions-open.md`
  - *Done differently:* the 50 bundled images are synthetic shape scenes generated by the chapter's own code (CC0, card `data/cards/shapes-synthetic.md`), so a tiny model learns them on a laptop: held-out question accuracy 0% → 77%. Cards added for the full runs: `captions-open.md` (Visual Genome, CC BY 4.0) and `finevision-sub.md` (marked non-commercial until its permissive subsets are listed, T186).
- [X] T102 [US3] Write `chapters/ch13_vision/main.py`:
  - pixels → patches (export `omni/vision/patch.py`); ViT-tiny from scratch, trained with a captioning objective (export `omni/vision/vit.py`);
  - using a reused encoder, with the `♻️ Reused component` callout + license (export `omni/vision/reused_siglip.py`);
  - MLP projector (`omni/vision/projector.py`); visual token compression (`omni/vision/compress.py`); resolution and tiling;
  - image-text data and collation (`omni/data/multimodal/image_text.py`, `omni/data/multimodal/collate.py`);
  - VLM assembly (`omni/vision/vlm.py`); align stage (frozen encoder + LM, train projector: `omni/train/stages/align.py`); VLM SFT stage (`omni/train/stages/vlm_sft.py`).
- [X] T103 [US3] Write `chapters/ch13_vision/chapter.toml` (`boundary_in = ["ch06/modern-base"]`, `reused_components = ["vision_encoder"]`), `configs/smoke.toml` and `full.toml`, exercises (warmup: count visual tokens per resolution; core: swap the projector for a perceiver-resampler; stretch: dynamic tiling) + solutions, and bonus `bonus/01_dynamic_resolution/`
- [ ] T104 [US3] Run the ch13 full config and the ViT-tiny from-scratch training. Save reference logs and VQA scores in `chapters/ch13_vision/expected/`; publish artifacts `ch13/vit-tiny` and `ch13/vlm-tiny`
  - *Pending (GPU):* `chapters/ch13_vision/expected/PENDING`. Smoke results are in `expected/outputs.md`; `artifacts/manifest.toml` lists ch13/vit-tiny and ch13/vlm-tiny as pending.

### Chapter 14: Audio — hearing speech

- [X] T105 [P] [US3] Write `chapters/ch14_audio/tests/test_reference.py`:
  - STFT matches `torch.stft`; the mel filterbank matches the HTK/Slaney formula values on 5 hand-checked bins;
  - log-mel output shape at 16 kHz;
  - WER/edit distance on known pairs (substitution/insertion/deletion);
  - conv subsampling yields 12.5 Hz frames;
  - the reused Whisper-encoder wrapper output dims (`@pytest.mark.net`).
- [X] T106 [P] [US3] Write `chapters/ch14_audio/tests/test_overfit.py` (ASR head memorizes 4 clips) and `tests/test_smoke.py`
- [X] T107 [P] [US3] Add `data/samples/audio/` (30 LibriSpeech/LibriTTS-R clips + transcripts in `data/samples/audio/transcripts.jsonl`, CC BY 4.0) and dataset cards `data/cards/librispeech.md` and `data/cards/libritts-r.md`
  - *Note:* 30 shortest LibriSpeech dev-clean clips (3.3 MB); LibriTTS-R has a card but no bundled clips. The chapter trains on synthetic tone speech (word error rate 1.1% on unseen utterances), because 30 real clips can only be memorized.
- [X] T108 [US3] Write `chapters/ch14_audio/main.py`:
  - waveforms and sampling rates; STFT → mel → log-mel from scratch (export `omni/audio/mel.py`);
  - audio encoder from scratch with conv subsampling + transformer (`omni/audio/encoder.py`); reused encoder with callout (`omni/audio/reused_whisper.py`);
  - ASR head and greedy decoding (`omni/audio/asr.py`); WER (`omni/audio/wer.py`);
  - audio-text data (`omni/data/multimodal/audio_text.py`); speech-in LM assembly and stages `asr` (`omni/train/stages/asr.py`) and `speech_in_sft` (`omni/train/stages/speech_in_sft.py`).
- [X] T109 [US3] Extend `omni/cli/chat.py` with `--audio PATH` input (speech in → text out) and `--image PATH` input
- [ ] T110 [US3] Write `chapters/ch14_audio/chapter.toml` (`boundary_in = ["ch06/modern-base"]`, `reused_components = ["audio_encoder"]`), configs, exercises (warmup: plot a mel spectrogram; core: add SpecAugment; stretch: CTC vs. attention decoding) + solutions, and bonus `bonus/01_ctc_vs_attention/`, `bonus/02_audio_captioning/`. Run the full config; publish artifacts `ch14/audio-enc` and `ch14/speech-in`; record the WER range in `expected/outputs.md`
  - *Pending (GPU):* `chapters/ch14_audio/expected/PENDING` (LibriSpeech train-clean-100 runs; publish ch14/audio-enc and ch14/speech-in). Everything else in this task is done, including the bonus folders.

### Chapter 15: Video — time and sync

- [X] T111 [P] [US3] Write `chapters/ch15_video/tests/test_reference.py`:
  - frame sampler returns the correct timestamps at a given fps and max_frames;
  - time-aligned multimodal RoPE ids (temporal/height/width) match a hand-worked 2-frame + 1 s audio example;
  - interleaving orders audio and video tokens by timestamp;
  - mrope with a single 1-D stream equals standard RoPE (equivalence).
- [X] T112 [P] [US3] Write `chapters/ch15_video/tests/test_overfit.py` and `tests/test_smoke.py`. Add `data/samples/video/` (5 short openly licensed clips with QA in `annotations.jsonl`) and `data/cards/avqa-sub.md` (license marked `TO-VERIFY` until T186)
  - *Done differently:* the 5 bundled clips are synthetic (shapes that change color, with beeps; CC0, card `data/cards/av-shapes-synthetic.md`). `data/cards/avqa-sub.md` is marked TO-VERIFY and non-commercial until T186.
- [X] T113 [US3] Write `chapters/ch15_video/main.py`:
  - decoding and frame sampling (export `omni/video/decode.py`, `omni/video/sampling.py`);
  - token budgets for long video; time-aligned multimodal RoPE (export `omni/nn/modern/mrope.py`);
  - audio-video interleaving by time (`omni/video/interleave.py`); AV-QA data (`omni/data/multimodal/video_text.py`) and stage `av_sft` (`omni/train/stages/av_sft.py`).
- [ ] T114 [US3] Write `chapters/ch15_video/chapter.toml` (`boundary_in = ["ch13/vlm-tiny", "ch14/speech-in"]`), configs, exercises (warmup: compute tokens per minute of video; core: adaptive frame sampling; stretch: a temporal grounding question type) + solutions, and bonus `bonus/01_long_video_token_budget/`. Run the full config; publish artifact `ch15/av-tiny`
  - *Pending (GPU):* `chapters/ch15_video/expected/PENDING`. *Deviation:* `boundary_in` lists only `ch14/speech-in`, which `configs/full.toml` starts from; loading the image connector of `ch13/vlm-tiny` as well needs per-part initialization, not built yet.

**Checkpoint**: US3 is complete (release R4).

---

## Phase 6: User Story 4 — Make the model speak, in real time (Priority: P2)

**Goal**: speech tokenizers/codecs, a streaming Thinker–Talker, and full-duplex conversation.

**Independent Test**: chapter 17 terminal demo (`omni chat --audio --speak`): spoken input → streamed spoken answer with measured time to first audio; chapter 18 interruption demo.

### Chapter 16: Discrete tokenizers for images and audio

- [X] T115 [P] [US4] Write `chapters/ch16_tokenizers_vq_codec/tests/test_reference.py`:
  - *Note:* the residual-quantizer check is done in latent space, where the error falls with every codebook by construction. On audio after a CPU-length run, extra codebooks add nothing yet: the decoder is the limit (`expected/outputs.md`).
  - the VQ straight-through estimator passes gradients to the encoder;
  - EMA codebook update formula; FSQ quantization levels;
  - RVQ reconstruction error decreases monotonically with each added codebook;
  - the scratch codec produces 12.5 Hz frames and the stated bitrate (bits = n_codebooks × log2(codebook_size) × frame_rate);
  - the reused Mimi wrapper encode→decode round trip shapes (`@pytest.mark.net`).
- [X] T116 [P] [US4] Write `chapters/ch16_tokenizers_vq_codec/tests/test_overfit.py` (codec reconstructs 2 clips with multi-scale STFT loss below threshold) and `tests/test_smoke.py`
- [X] T117 [US4] Write `chapters/ch16_tokenizers_vq_codec/main.py`:
  - *Deviation:* the reused Mimi codec loads through `transformers` (new `reused` dependency group), not a plain-PyTorch port: Mimi's streaming convolutions, inner transformers and split quantizers make a faithful port large. It is the only place where `omni/` imports `transformers`.
  - why discrete tokens; VQ-VAE for images (export `omni/tokenizers/vq.py`); FSQ (`omni/tokenizers/fsq.py`); residual VQ (`omni/tokenizers/rvq.py`);
  - a neural speech codec from scratch: conv encoder/decoder + RVQ + multi-scale STFT loss, with optional adversarial loss as a bonus (`omni/tokenizers/codec_scratch.py`, `omni/audio/losses.py`);
  - the reused Mimi codec with callout (`omni/tokenizers/reused_mimi.py`);
  - frame rate vs. bitrate vs. sequence length trade-offs (measured); stages `vq` and `codec` (`omni/train/stages/vq.py`, `omni/train/stages/codec.py`);
  - the responsible-use callout.
- [ ] T118 [US4] Write `chapters/ch16_tokenizers_vq_codec/chapter.toml` (`reused_components = ["speech_codec"]`), `configs/smoke.toml`, `configs/vq_image_full.toml`, `configs/codec_full.toml`, exercises (warmup: compute bitrates; core: measure codebook usage and fix dead codes; stretch: semantic distillation) + solutions, and bonus `bonus/01_semantic_distillation/`, `bonus/02_frame_rate_tradeoffs/`. Run the full configs; publish artifacts `ch16/vq-image` and `ch16/rvq-codec` with reconstruction metrics in `expected/outputs.md`
  - *Done, except the GPU runs:* `chapters/ch16_tokenizers_vq_codec/expected/PENDING`. The speech codec's full config is `configs/full.toml` (the checker requires that name), not `codec_full.toml`.

### Chapter 17: Speaking — streaming speech output

- [X] T119 [P] [US4] Write `chapters/ch17_speech_out/tests/test_reference.py` (delay-pattern build/unbuild are exact inverses for 8 codebooks; Talker conditioning shapes from Thinker hidden states; latency util measures first-frame time with an injected clock) and `tests/test_equivalence.py` (the streaming generator yields the same codec frames as offline generation under a fixed seed)
- [X] T120 [P] [US4] Write `chapters/ch17_speech_out/tests/test_overfit.py` (Talker memorizes 4 text→speech pairs) and `tests/test_smoke.py`
- [X] T121 [US4] Implement the speech-instruction synthesis recipe `omni/data/multimodal/synth_speech.py` (exported from ch17): convert text instructions/answers to speech with an open, permissively licensed TTS, with built-in synthetic voices only (the TTS choice is recorded in `data/cards/spoken-instruct-en.md`, license `TO-VERIFY` until T186). Add 20 sample pairs to `data/samples/audio/spoken_instruct/`
  - *Note:* the 20 samples use the built-in tone voice (synthetic, CC0). Which openly licensed text-to-speech system to use for the full run is left to T186, recorded in `data/cards/spoken-instruct-en.md`.
- [X] T122 [US4] Write `chapters/ch17_speech_out/main.py`:
  - the Thinker–Talker idea (diagram); the multi-codebook delay pattern (export `omni/audio/delay_pattern.py`);
  - the Talker transformer conditioned on Thinker hidden states (`omni/audio/talker.py`); the talker stage with the Thinker frozen (`omni/train/stages/talker.py`);
  - streaming generation of text + codec frames (`omni/audio/streaming.py`); measuring first-audio latency (`omni/audio/latency.py`);
  - the responsible-use callout (no voice cloning of real people).
- [X] T123 [US4] Extend `omni/cli/chat.py` with `--speak` (stream Talker audio to the speakers via soundfile/sounddevice fallback to WAV files) and print `first_audio_ms` per turn
- [ ] T124 [US4] Write `chapters/ch17_speech_out/chapter.toml` (`boundary_in = ["ch14/speech-in"]`, `reused_components = ["speech_codec"]`), configs, exercises (warmup: visualize the delay pattern; core: add a speaking-rate control token; stretch: the depth-transformer variant) + solutions, and bonus `bonus/01_depth_transformer/`, `bonus/02_builtin_voice_styles/`. Run the full config; publish artifact `ch17/thinker-talker`; record the first-audio latency on the reference GPU in `expected/outputs.md`
  - *Pending (GPU):* `chapters/ch17_speech_out/expected/PENDING`. Smoke results: 95% of unseen answers spoken frame-exact.

### Chapter 18: Full-duplex conversation

- [X] T125 [P] [US4] Write `chapters/ch18_duplex/tests/test_reference.py`:
  - energy-based VAD detects speech start/end on samples;
  - the barge-in state machine follows listening → thinking → speaking → interrupted → listening;
  - two-stream alignment at 12.5 Hz keeps user and model frames in lockstep;
  - in simulation with an injected clock, interruption stops output within 200 ms.
- [X] T126 [P] [US4] Write `chapters/ch18_duplex/tests/test_overfit.py` and `tests/test_smoke.py`. Implement the synthetic overlapping-dialogue generator `omni/data/multimodal/synth_duplex.py` (exported from ch18) with 5 sample dialogues in `data/samples/audio/duplex/`
- [X] T127 [US4] Write `chapters/ch18_duplex/main.py`:
  - half-duplex baseline: VAD (export `omni/audio/vad.py`) + turn-taking with barge-in (`omni/audio/turn_taking.py`);
  - Moshi-style full duplex: parallel user/model streams, inner-monologue text, and interruption handling (`omni/audio/duplex.py`); the duplex stage (`omni/train/stages/duplex.py`);
  - comparing latency and naturalness; the responsible-use callout.
- [ ] T128 [US4] Write `chapters/ch18_duplex/chapter.toml` (`boundary_in = ["ch17/thinker-talker"]`), configs, exercises (warmup: tune VAD thresholds; core: add backchannel tokens; stretch: an end-of-turn predictor) + solutions, and bonus `bonus/01_backchannels/`. Run the full config; publish artifact `ch18/duplex`
  - *Pending (GPU):* `chapters/ch18_duplex/expected/PENDING`. Smoke results: 95% of replies right, median stop 240 ms after a cut-in.

**Checkpoint**: US4 is complete (release R5).

---

## Phase 7: User Story 6 — Post-train and align (text) (Priority: P3)

**Goal**: SFT, LoRA, DPO, and GRPO by hand, with measurable eval gains. Omni post-training (ch21) is delivered in the US5 phase, because it needs the ch20 omni model.

**Independent Test**: quickstart V8. SFT improves the instruction-following mini eval; GRPO improves GSM8K-mini by the documented margin.

### Chapter 11: Instruction tuning and LoRA

- [X] T129 [P] [US6] Write `chapters/ch11_sft_lora/tests/test_reference.py` (chat template render/parse round trip, including modality placeholder segments; loss mask covers assistant tokens only; IFEval-mini scorer on fixtures) and `tests/test_equivalence.py` (the LoRA-merged model gives the same logits as base + adapter; LoRA with rank = full width can match full fine-tune updates on a toy problem)
- [X] T130 [P] [US6] Write `chapters/ch11_sft_lora/tests/test_overfit.py` and `tests/test_smoke.py`. Add `data/cards/smoltalk-en.md` + 200 sample dialogues in `data/samples/text/sft_sample.jsonl`
  - *Done differently:* the 200 sample dialogues are synthetic instruction conversations made by `ifeval_mini.make_dialogue` (CC0, card `data/cards/ifeval-mini-dialogues.md`), so a tiny model learns them on a laptop. `data/cards/smoltalk-en.md` (Apache-2.0) covers the full run. A `tests/test_stages.py` checks `omni train sft`/`lora` and `omni chat` with the template.
- [X] T131 [US6] Write `chapters/ch11_sft_lora/main.py`:
  - *Note:* task modules expose `make_dialogue`, `eval_items` and `score`, so `data.path = "task:<name>"` feeds training and `task_score` evaluates; Chapter 12's GSM8K-mini uses the same shape. LoRA saves the merged model in `checkpoints/merged`.
  - base vs. chat models; chat templates with special tokens (export `omni/train/chat_template.py`); loss masking;
  - the SFT stage (`omni/train/sft.py`, `omni/train/stages/sft.py`); LoRA from scratch with merge/unmerge (`omni/train/lora.py`, `omni/train/stages/lora.py`); QLoRA intuition;
  - a mini instruction-following eval (`omni/eval/tasks/ifeval_mini.py`).
- [ ] T132 [US6] Write `chapters/ch11_sft_lora/chapter.toml` (`boundary_in = ["ch06/modern-base"]`), configs, exercises (warmup: render a conversation; core: LoRA on attention only vs. all linears; stretch: DoRA) + solutions. Run the full config; publish artifact `ch11/sft-tiny`; record eval gains in `expected/outputs.md`
  - *Done, except the GPU run:* `chapters/ch11_sft_lora/expected/PENDING`. Smoke results (0% → 88%; LoRA 82%–83%) are in `expected/outputs.md`. Configs: `smoke`, `full`, `lora_smoke`, `lora_full`.

### Chapter 12: Preferences and reinforcement learning

- [X] T133 [P] [US6] Write `chapters/ch12_pref_rl/tests/test_reference.py`:
  - DPO loss equals the hand-computed value on a 2-example batch;
  - the reference model stays frozen;
  - GRPO group-normalized advantages; the KL estimator formula;
  - the GSM8K-mini answer extractor and verifiable reward on fixtures.
- [X] T134 [P] [US6] Write `chapters/ch12_pref_rl/tests/test_equivalence.py` (the KV-cache rollout engine gives the same samples as no-cache sampling under a fixed seed), plus `tests/test_overfit.py` and `tests/test_smoke.py`
  - *Note:* `tests/test_stages.py` also checks `omni train dpo`/`grpo` and that `omni chat` loads `checkpoints/policy`.
- [X] T135 [US6] Write `chapters/ch12_pref_rl/main.py`:
  - *Done differently:* the smoke run's GSM8K-mini problems are made up in GSM8K's format (one step, numbers below 20); real GSM8K (MIT, card `data/cards/gsm8k.md`) is read by the same module for the full run. DPO pairs are on-policy, ranked by the checker; DPO adds an optional fine-tuning term (`dpo.nll_weight`) because plain DPO lowers accuracy here.
  - preference data; DPO (export `omni/train/dpo.py`, `omni/train/stages/dpo.py`);
  - verifiable rewards (`omni/train/rewards.py`); the rollout engine (`omni/train/rollout.py`); GRPO (`omni/train/grpo.py`, `omni/train/stages/grpo.py`);
  - reasoning-format rewards; the GSM8K-mini eval (`omni/eval/tasks/gsm8k_mini.py`); pitfalls (reward hacking, KL collapse).
- [ ] T136 [US6] Write `chapters/ch12_pref_rl/chapter.toml` (`boundary_in = ["ch11/sft-tiny"]`), configs (smoke, dpo_full, grpo_full, eval), exercises (warmup: inspect preference pairs; core: add a length penalty; stretch: GSPO) + solutions, and bonus `bonus/01_reward_model_and_ppo/`, `bonus/02_dr_grpo_dapo_gspo/`. Run the full configs; publish artifact `ch12/grpo-tiny`; record the GSM8K-mini gain in `expected/outputs.md`
  - *Done, except the GPU runs:* `chapters/ch12_pref_rl/expected/PENDING`. Configs are named `smoke` (GRPO), `full` (GRPO), `sft_smoke`, `sft_full`, `dpo_smoke`, `dpo_full` and `eval` (`full.toml` is the checker's required name). Smoke: GRPO 56% → 64% greedy, 32% → 40% sampled.

**Checkpoint**: US6 (text) is complete (release R3).

---

## Phase 8: User Story 7 — Evaluate, optimize, and ship (Priority: P3)

**Goal**: one-command multi-modality eval report; quantization; streaming server + demo.

**Independent Test**: quickstart V9. Eval any checkpoint → report; int4 quantize → memory drop within tolerance; `omni serve` demo works.

### Chapter 22: Evaluation done right

- [X] T137 [P] [US7] Write `chapters/ch22_eval/tests/test_reference.py`:
  - *Note:* the AV-QA and TTS scorers wrap the chapters' own scorers; tests use fake and tiny random models. The speech-out task also reports `asr_wer_reference`, the recognizer's WER on the clean built-in voice.
  - multiple-choice accuracy scorer;
  - HumanEval-mini execution in a sandboxed subprocess with timeout;
  - VQA-mini normalized-answer scoring; caption CIDEr-lite on fixtures;
  - WER task wiring; TTS-intelligibility (ASR-WER of generated speech);
  - AV-QA scorer; the contamination n-gram checker;
  - report merge → schema-valid `report.json`.
- [X] T138 [P] [US7] Write `chapters/ch22_eval/tests/test_smoke.py` (`omni eval` on a random tiny checkpoint with `--tasks core-mini,vqa-mini` on CPU < 5 min)
- [X] T139 [US7] Write `chapters/ch22_eval/main.py`:
  - *Note:* task modules declare `MODEL_KINDS` and `GROUP` (Chapter 11's `ifeval_mini` already used `KINDS` for its instruction kinds). Caption CIDEr-lite lives in `vqa_mini.py`. Quantized checkpoints are loaded through Chapter 23's `omni.infer.quant.load_quantized`, found by name so Chapter 22 does not import a later chapter.
  - what to measure and why; the harness (export `omni/eval/harness.py`); tasks (`omni/eval/tasks/core_mini.py`, `humaneval_mini.py`, `vqa_mini.py`, `wer_librispeech_mini.py`, `tts_intelligibility.py`, `avqa_mini.py`);
  - latency and memory measurement (`omni/eval/latency.py`); contamination checks (`omni/eval/contamination.py`); the report card (`omni/eval/report.py`, using `omni/core/report.py`);
  - reading results honestly (ranges, seeds, variance).
- [X] T140 [US7] Implement `omni/cli/eval.py` (`omni eval --config --ckpt --tasks`), writing `report.json` + a markdown table. Add eval dataset cards in `data/cards/` for each task's source
  - *Note:* cards added for the two new sources (`core-mini`, `humaneval-mini`); the other tasks reuse existing cards (shapes, tone speech, AV shapes, LibriSpeech, GSM8K).
- [ ] T141 [US7] Write `chapters/ch22_eval/chapter.toml`, configs, exercises (warmup: add a task; core: a bootstrap confidence interval; stretch: an LLM-as-judge with known biases) + solutions, and bonus `bonus/01_lm_eval_harness_comparison/`, `bonus/02_lmms_eval_comparison/` (labeled comparisons). Evaluate the `ch17/thinker-talker` artifact and save the report in `expected/`
  - *Done, except the full evaluation:* `chapters/ch22_eval/expected/PENDING` (needs the `ch17/thinker-talker` artifact). `expected/outputs.md` records the smoke checkpoints' scores. The chapter does not train, so it has no `configs/full.toml` (`compute.full = "none"`); `configs/speech_full.toml` points the speech task at LibriSpeech.

### Chapter 23: Inference, quantization and serving

- [X] T142 [P] [US7] Write `chapters/ch23_inference_serving/tests/test_equivalence.py`:
  - batched decode == sequential decode;
  - speculative decoding with greedy acceptance gives output identical to target-only greedy;
  - int8 weight-only dequant error ≤ 1e-2 relative and model logits close;
  - int4 group-wise (g = 128) error bounds;
  - the streaming pipeline preserves text/audio ordering.
- [X] T143 [P] [US7] Write `chapters/ch23_inference_serving/tests/test_server.py` per contracts/serving-api.md, using FastAPI TestClient:
  - *Deviation:* the server's models read text: `/v1/chat` returns 400 for image or audio parts, and microphone audio drives the voice detector and barge-in but is not transcribed (the client is told to type).
  - `GET /health` fields; `POST /v1/chat` text+image+audio request/response shape;
  - WebSocket `/v1/realtime` message types in both directions;
  - `turn.done` includes `latency_ms.first_token` and `first_audio`;
  - an `interrupt` stops `audio.delta` within 200 ms (simulated clock);
  - default bind `127.0.0.1`; no endpoint accepts voice uploads (FR-040).
- [X] T144 [US7] Write `chapters/ch23_inference_serving/main.py`:
  - the latency path end to end; inference engine with KV cache and batching (export `omni/infer/engine.py`, `omni/infer/batching.py`);
  - streaming text + audio (`omni/infer/streaming.py`); speculative decoding (`omni/infer/speculative.py`); int8 and int4 quantization from scratch (`omni/infer/quant.py`);
  - the server (`omni/infer/server.py`); running on a laptop (CPU/MPS); the responsible-use callout.
- [X] T145 [US7] Create the static demo page `omni/infer/static/index.html` (vanilla JS: mic capture PCM16 16 kHz 80 ms chunks, image upload, chat log, streamed audio playback, interrupt button, latency display) speaking the `/v1/realtime` protocol
- [X] T146 [US7] Implement `omni/cli/serve.py` (`--ckpt --port --host --quant {none,int8,int4} --duplex`; warn when host is not localhost) and `omni/cli/quantize.py` (`--ckpt --mode int8|int4`)
  - *Deviation:* `--duplex` is accepted and explains that full-duplex serving is not part of this server yet (Chapter 18's notebook runs the duplex model).
- [X] T147 [US7] Write `chapters/ch23_inference_serving/chapter.toml` (`boundary_in = ["ch17/thinker-talker"]`), configs, exercises (warmup: measure tokens/s vs. batch size; core: a KV-cache eviction policy; stretch: a draft model trained by distillation) + solutions, and bonus `bonus/01_vllm_omni_comparison/` (practitioner path), `bonus/02_on_device_laptop/`. Save the quantization memory/quality table in `expected/outputs.md`

**Checkpoint**: US7 is complete.

---

## Phase 9: User Story 8 — Scale up and the practitioner shortcut (Priority: P3)

**Goal**: distributed training that runs on 2–8 GPUs or as a CPU simulation; a cost guide; fine-tuning open omni models.

**Independent Test**: quickstart V10. 2-GPU FSDP run at or above the documented efficiency; CPU simulation; `omni plan`.

### Chapter 10: Multi-GPU and distributed training

- [X] T148 [P] [US8] Write `chapters/ch10_distributed/tests/test_equivalence.py`, CPU `gloo` with 2 spawned processes:
  - DDP gradients equal single-process gradients;
  - an FSDP2-sharded state dict save→load equals the full state dict;
  - column/row-parallel linear (TP) equals dense;
  - a toy 1F1B pipeline schedule gives the same loss as sequential;
  - ring attention (CP) equals full attention;
  - expert-parallel all-to-all MoE equals local MoE.
- [X] T149 [P] [US8] Write `chapters/ch10_distributed/tests/test_multigpu.py` (`@pytest.mark.multigpu`: 2-GPU DDP/FSDP throughput ≥ 1.8× single GPU) and `tests/test_smoke.py` (`--simulate --world-size 4` on CPU)
  - *Note:* the smoke test runs `omni train pretrain --simulate 4` (the launcher's simulate mode is a flag of `omni train`, because chapter sources cannot have a `__main__` guard). The multi-GPU test is skipped without 2 GPUs.
- [X] T150 [US8] Write `chapters/ch10_distributed/main.py`:
  - *Note:* data parallelism is a minimal in-place implementation (broadcast + gradient hooks) rather than PyTorch's DDP wrapper, so parameter names and checkpoints stay unchanged. Each strategy ships a check function (`*_matches_*`) that the chapter and tests run through `simulate`. Expert parallelism is forward-only.
  - why parallelism; collectives (all-reduce, all-gather, reduce-scatter, all-to-all) with CPU demos;
  - DDP (export `omni/train/distributed/ddp.py`); FSDP2 with `fully_shard` (`omni/train/distributed/fsdp.py`);
  - TP (`omni/train/distributed/tp.py`), PP (`omni/train/distributed/pp.py`), CP (`omni/train/distributed/cp.py`), EP (`omni/train/distributed/ep.py`) as minimal picotron-style implementations;
  - the launcher with a `--simulate` mode (`omni/train/distributed/launch.py`); communication overlap; choosing a strategy.
- [X] T151 [US8] Export `distributed_hooks(config, base: TrainHooks) -> TrainHooks` in `omni/train/distributed/launch.py`. It returns `base` with `wrap_model` set for `parallel.strategy` in {ddp, fsdp, fsdp+ep} and unchanged for `single`. Use it from ch10's configs via `omni train pretrain --config chapters/ch10_distributed/configs/fsdp.toml`. Add `tests/test_hooks.py`: single → identical to `hooks_from_config`; ddp under 2-process gloo → same loss as single-process. No ch05 or ch08 module is edited
  - *Note:* `distributed_hooks` supports `single`, `ddp` and `fsdp`; `fsdp+ep` raises a clear error (a differentiable all-to-all is bonus 02 territory). `omni train` uses it under `torchrun`; resuming distributed runs is not supported yet. The hooks test checks both ddp and fsdp against one process.
- [ ] T152 [US8] Write `chapters/ch10_distributed/chapter.toml`, `configs/smoke.toml`, `configs/ddp.toml`, `configs/fsdp.toml`, exercises (warmup: measure all-reduce bandwidth; core: FSDP + activation checkpointing; stretch: 2-D parallel TP×DP) + solutions, and bonus `bonus/01_comm_overlap/`, `bonus/02_torchtitan_megatron_tour/`. Run on 2+ GPUs; save the scaling-efficiency table in `expected/outputs.md`
  - *Done, except the GPU run:* `chapters/ch10_distributed/expected/PENDING` (2-GPU scaling table). `configs/full.toml` is the base that `ddp.toml` and `fsdp.toml` extend.

### Appendices for US8

- [X] T153 [P] [US8] Write `docs/hardware-and-cost.md` and `appendix/E_hardware_cost/README.md`: GPU memory/throughput table, cloud pricing method (with date), how to estimate with `omni plan`, worked examples for the baseline and pro tiers
  - *Note:* worked examples use `omni plan` output for the baseline (24 h on one 24 GB GPU), pro (8×H100 for 8 h at 90% scaling efficiency) and free-notebook budgets.
- [ ] T154 [US8] Write `appendix/G_practitioner_finetune_open_omni/main.py` (chapter anatomy): when to build vs. fine-tune (decision guide), then fine-tuning a small open omni model with LoRA on a custom spoken-QA task using `transformers`/`peft`/`trl` (practitioner group only). Add `appendix/G_practitioner_finetune_open_omni/tests/test_smoke.py` (`@pytest.mark.net`, tiny random-weight model), configs, and expected outputs
  - *Done, except the full run:* the smoke run fine-tunes `hf-internal-testing/tiny-random-LlamaForCausalLM` on spoken-instruction transcripts (0% → 13% exact). The full config names Qwen2.5-Omni-7B (card: Apache 2.0); its audio fine-tune is pending (`expected/PENDING`). Tests needing the Hub are marked `net`.

**Checkpoint**: US8 is complete.

---

## Phase 10: User Story 5 — Capstone: train a tiny omni model with one command (Priority: P2)

**Goal**: unified omni architecture, omni post-training, image generation add-on, and the `omni speedrun` tiers with report card and leaderboard.

**Independent Test**: quickstart V7. Smoke tier < 30 min on a laptop; baseline ≤ 24 h / ≤ $50; pro ≤ 8 h / ≤ $300 with higher scores on every modality; report card validates; `omni submit` writes an entry.

**Depends on**: US2 (backbone + efficiency), US3, US4, US6 (ch11/ch12 code), US7 (eval + inference), US8 (FSDP/EP for the pro tier).

### Chapter 19: Generating images inside the model

- [X] T155 [P] [US5] Write `chapters/ch19_imagegen/tests/test_reference.py`:
  - tiny VAE encode/decode shapes (64×64 → 8×8×4);
  - the flow-matching loss on a 2-D toy distribution decreases, and the Euler sampler recovers the toy modes;
  - classifier-free guidance formula;
  - AR image-token generation produces valid VQ indices;
  - the combined LM + flow loss weighting.
- [X] T156 [P] [US5] Write `chapters/ch19_imagegen/tests/test_overfit.py` and `tests/test_smoke.py`
- [X] T157 [US5] Write `chapters/ch19_imagegen/main.py`:
  - two ways to generate images in an LM; (a) autoregressive over VQ tokens from ch16 (export `omni/imagegen/ar_head.py`);
  - (b) tiny VAE (`omni/imagegen/vae.py`) + flow-matching head on the shared backbone (`omni/imagegen/flow_head.py`) + sampler with CFG (`omni/imagegen/sampler.py`);
  - the stage `imagegen` (`omni/train/stages/imagegen.py`); a measured quality-per-FLOP comparison.
- [ ] T158 [US5] Write `chapters/ch19_imagegen/chapter.toml` (`boundary_in = ["ch16/vq-image", "ch06/modern-base"]`), configs, exercises (warmup: visualize the flow trajectory; core: vary sampling steps; stretch: image editing via conditioning) + solutions. Run the full config; publish artifact `ch19/imagegen`
  - *Done, except the GPU run:* `chapters/ch19_imagegen/expected/PENDING` (full config on Chapter 06's model; publish `ch19/imagegen`).

### Chapter 20: Unified omni architecture and training curriculum

- [X] T159 [P] [US5] Write `chapters/ch20_omni/tests/test_reference.py`:
  - the assembled Thinker accepts a mixed batch (text + image + audio + video) and returns logits with the right shapes;
  - modality placeholders expand to the right token counts;
  - the mixture-of-transformers option with shared weights equals the dense model;
  - stage freezing leaves frozen parameters bit-identical after an optimizer step;
  - the modality-balancing sampler hits target ratios within ±2%.
- [X] T160 [P] [US5] Write `chapters/ch20_omni/tests/test_overfit.py` (omni model memorizes 1 example per modality) and `tests/test_smoke.py`
- [X] T161 [US5] Write `chapters/ch20_omni/main.py`:
  - the design space: adapter vs. native early fusion; separate Talker vs. multi-stream vs. interleaved speech tokens; discrete vs. diffusion image output; shared vs. modality-specific weights (MoT);
  - the decision guide by compute budget;
  - the Thinker assembly (export `omni/omni_model/thinker.py`, `omni/omni_model/assemble.py`);
  - the staged curriculum S1–S5 with freeze/unfreeze (`omni/omni_model/stages.py`); cross-modal data balancing (`omni/omni_model/balance.py`); the stage `omni_pretrain` (`omni/train/stages/omni_pretrain.py`).
- [X] T162 [US5] Write `chapters/ch20_omni/quiz.md`: a 10-question comprehension quiz on the omni design trade-offs (SC-009) with an answer key in `chapters/ch20_omni/solutions/quiz_answers.md`
- [ ] T163 [US5] Write `chapters/ch20_omni/chapter.toml` (`boundary_in = ["ch15/av-tiny", "ch17/thinker-talker"]`), configs, exercises (warmup: count tokens per modality in a batch; core: change the mixture weights and measure regression; stretch: the MoT variant) + solutions. Run the full config; publish artifact `ch20/omni-base`
  - *Done, except the GPU run:* `chapters/ch20_omni/expected/PENDING` (full config from `ch15/av-tiny`; publish `ch20/omni-base`).

### Chapter 21: Omni post-training and safety (also completes US6 acceptance scenario 3)

- [X] T164 [P] [US5] Write `chapters/ch21_omni_posttrain/tests/test_reference.py`:
  - the multimodal chat template renders image/audio/video segments and spoken turns;
  - the mixed-modality collator; loss masking across modalities;
  - the text-regression guard flags a drop beyond tolerance;
  - the safety-refusal mini eval scorer.
- [X] T165 [P] [US5] Write `chapters/ch21_omni_posttrain/tests/test_overfit.py` and `tests/test_smoke.py`. Add `data/cards/omni-instruct-mix.md` and `data/cards/safety-mini.md` with samples
- [X] T166 [US5] Write `chapters/ch21_omni_posttrain/main.py`:
  - multimodal and spoken instruction data; omni SFT; omni DPO/GRPO with verifiable multimodal rewards (export `omni/omni_model/posttrain.py`, `omni/train/stages/omni_sft.py`);
  - keeping text skills (regression guard); basic safety behavior and refusal evals (`omni/eval/tasks/safety_mini.py`); the responsible-use callout.
- [ ] T167 [US5] Write `chapters/ch21_omni_posttrain/chapter.toml` (`boundary_in = ["ch20/omni-base"]`), configs, exercises (warmup: render a spoken multimodal conversation; core: tune the mixture to avoid text regression; stretch: multimodal GRPO reward design) + solutions. Run the full config; publish artifact `ch21/omni-sft`; record eval deltas (omni up, text regression within tolerance) in `expected/outputs.md`
  - *Done, except the GPU run:* `chapters/ch21_omni_posttrain/expected/PENDING` (full config from `ch20/omni-base`; publish `ch21/omni-sft`). Smoke deltas are in `expected/outputs.md`.

### Chapter 24 + speedrun: the omni speedrun

- [X] T168 [P] [US5] Write `tests/speedrun/test_speedrun_smoke.py` (`@pytest.mark.slow`): `omni speedrun --tier smoke` completes S0–S6 on CPU in < 30 min and produces a schema-valid `runs/<id>/report.json` with all five score groups and `first_audio_ms`
- [X] T169 [P] [US5] Write `tests/speedrun/test_speedrun_config.py`:
  - every `speedrun/configs/*.toml` loads;
  - `all_from_scratch.toml` contains no `reused:*` values;
  - baseline/pro estimates via `omni/core/estimate.py` fit the tier limits;
  - every stage can resume from `artifact:speedrun/<tier>/S<k>`;
  - `omni submit` rejects a report missing `config_sha`/`git_commit` or over the tier limits.
- [X] T170 [US5] Write `speedrun/configs/smoke.toml`, `baseline.toml` (~0.2B dense Thinker, ~40M Talker, the stage budgets from research R11), and `pro.toml` (~0.8B MoE / ~0.2B active, ~120M Talker, FSDP+EP, optional fp8), plus `all_from_scratch.toml` (`extends` baseline; `scratch:ch13/vit-tiny`, `scratch:ch14/audio-enc`, `scratch:ch16/rvq-codec`), `duplex.toml`, and `imagegen.toml`
- [X] T171 [US5] Write `chapters/ch24_capstone/main.py`:
  - the whole pipeline on one page (diagram);
  - stage orchestration S0 tokenizer → S1 text pretrain → S2 alignment → S3 joint omni pretrain → S4 omni SFT → S5 Talker → S6 eval + report, with resume and per-stage time/cost tracking (export `omni/speedrun/stages.py`, `omni/speedrun/orchestrate.py`). Each stage gets `distributed_hooks(config, hooks_from_config(config))`, so the pro tier runs FSDP+EP with no stage code changes;
  - the tiers and how they differ only by config; the all-from-scratch mode; the add-ons; reading the report card; submitting to the leaderboard.
- [X] T172 [US5] Implement `omni/cli/speedrun.py` (`--tier {smoke,baseline,pro} --from-scratch --addons duplex,imagegen,second_language`) and `omni/cli/submit.py`, which validates the report via `omni/core/report.py` and writes `leaderboard/entries/<run_id>.json`
- [X] T173 [US5] Implement `tools/build_leaderboard.py` (generates `LEADERBOARD.md` grouped by tier, sorted by omni score, then time). Add a CI step in `.github/workflows/ci.yml` that validates every `leaderboard/entries/*.json` against the schema
- [X] T174 [US5] Write `chapters/ch24_capstone/chapter.toml`, exercises (warmup: read a report card; core: an ablation such as removing S2 and measuring the effect; stretch: design your own tier) + solutions
- [ ] T175 [US5] Execute and log the **baseline** reference run on one 24 GB GPU: confirm ≤ 24 h or ≤ US$50 and first-audio < 1 s (SC-004, SC-005). Publish artifacts `speedrun/baseline/S0`…`S5`; save the report to `leaderboard/entries/` and `chapters/ch24_capstone/expected/`; update the research R11 budgets with measured numbers in `dev/LOG.md`
  - *Pending:* needs one 24 GB GPU (`chapters/ch24_capstone/expected/PENDING`). `omni plan` estimates 19.9 h and US$7.95.
- [ ] T176 [US5] Execute and log the **pro** reference run on 8×H100: confirm ≤ 8 h or ≤ US$300 and scores above baseline on every modality. Publish artifacts `speedrun/pro/S0`…`S5`; save the report
  - *Pending:* needs 8×H100 (`chapters/ch24_capstone/expected/PENDING`).
- [ ] T177 [US5] Execute and log an **all_from_scratch** baseline run. Record its time/cost/quality difference vs. the default in `chapters/ch24_capstone/expected/outputs.md` (FR-042)
  - *Pending:* needs one 24 GB GPU (`chapters/ch24_capstone/expected/PENDING`).

### Add-ons: imagegen, duplex, second language (FR-043)

- [X] T178 [P] [US5] Verify the `imagegen.toml` and `duplex.toml` add-on stages run after S5 in smoke mode (extend `tests/speedrun/test_speedrun_config.py`) and document them in `chapters/ch24_capstone/main.py`
- [X] T179 [US5] Create the "add your own language" recipe `chapters/ch24_capstone/bonus/01_add_your_own_language/` (README + `main.py`):
  - tokenizer extension (add merges for the new language without breaking English ids);
  - text + speech data sourcing; adapting the Talker; per-language eval.
- [ ] T180 [US5] Add the Spanish worked example: dataset cards `data/cards/fineweb2-es.md`, `data/cards/mls-es.md` (CC BY 4.0), `data/cards/commonvoice-es.md` (CC0) with samples; `speedrun/configs/spanish_smoke.toml` and `spanish.toml`; run it and save a Spanish report card in `chapters/ch24_capstone/bonus/01_add_your_own_language/expected/`
  - *Done, except the run:* cards, samples and both configs are in place; the Spanish report card waits for a GPU run of `spanish.toml` (`bonus/01_add_your_own_language/expected/PENDING`).

**Checkpoint**: US5 is complete. The capstone is reproducible with one command (release R6).

---

## Phase 11: User Story 9 — Contribute a chapter consistently (Priority: P3)

**Goal**: contributors can add chapters that pass the same gates. Most tooling already exists from Phase 2, and this phase can run any time after Phase 2.

**Independent Test**: copy the template, omit exercises → `check_chapters` fails, naming the missing part; complete it → checks pass on 3 OSes.

- [X] T181 [P] [US9] Write `tests/tools/test_template_flow.py`: `tools/new_chapter.py ch98 demo` into a temp dir; deleting `exercises/` makes `check_chapters` fail with "ch98: missing exercises/exercises.py"; filling every part makes it pass
- [X] T182 [P] [US9] Write `CONTRIBUTING.md`: setup, the chapter anatomy, single-source rules (edit `main.py`, never generated files), module ownership, test kinds, the Definition of Done, the style guide (short sentences, define terms, diagram palette), licenses, the responsible-use rules, and how to submit bonus topics
- [X] T183 [P] [US9] Create `.github/PULL_REQUEST_TEMPLATE.md` (Definition of Done checklist + constitution principles I–VII check) and `.github/ISSUE_TEMPLATE/{bug_report.md,chapter_proposal.md,content_error.md}`
- [X] T184 [US9] Write `docs/contributing-a-chapter.md`: a walkthrough that builds a tiny bonus topic end to end with `tools/new_chapter.py`, and add it to the `zensical.toml` nav

**Checkpoint**: US9 is complete.

---

## Phase 12: Polish & Cross-Cutting Concerns

- [X] T185 [P] Verify the license and version of each reused component (SigLIP2-base, the Whisper-class audio encoder, Mimi) from the official model cards. Update `omni/components.toml` (replace `TO-VERIFY`). If any is incompatible, pick an alternative and update research R8
  - *Done:* SigLIP2-base and Whisper-base are Apache-2.0, Mimi is CC-BY-4.0 (attribution, which the chapter and `omni/components.toml` give); all three revisions are pinned. No alternative was needed.
  - *Partly done (Phase 5):* the vision encoder (SigLIP2-base, Apache-2.0) and audio encoder (Whisper-base, Apache-2.0) licenses were read from their model cards on 2026-12-25 and pinned to revisions in `omni/components.toml`. Mimi is still TO-VERIFY.
- [X] T186 [P] Verify the licenses of every dataset card in `data/cards/`: set `noncommercial` flags; add `alternative` where gated or NC; confirm the chosen TTS license for spoken-instruct data and the AV-QA source license (replace `TO-VERIFY`)
- [X] T187 [P] Add the per-chapter feedback form link (4 questions: clarity 1–5, exercise completion, time spent, how often you re-read a paragraph) to `templates/chapter/main.py` and all chapter sources, pointing to a GitHub Discussions category. Document the pilot-testing protocol for SC-008/SC-009 in `dev/LOG.md`
- [ ] T188 Run the pilot study for each release (SC-001, SC-008, SC-009, SC-013): recruit at least 10 learners per Part via GitHub Discussions; collect the 4-question form, the ch20 quiz, and study hours for ch00–ch05; publish per-chapter results and the pass/fail of each criterion in `dev/LOG.md`. Open issues for chapters below target
  - *Pending:* needs real learners. The form and protocol are ready (T187, `dev/LOG.md`); GitHub Discussions must be turned on with a "Chapter feedback" category first.
- [X] T189 [P] Complete `docs/glossary.md` with every bold-on-first-use term across all chapters (add a check in `tools/check_chapters.py` that bold terms exist in the glossary)
- [X] T190 [P] Fill the `docs/patterns-and-practices.md` code pointers with concrete links to chapter sections that demonstrate each practice
- [X] T191 [P] Ensure every concept chapter cites ≥ 3 anchors in `docs/resources.md` (SC-012). Add missing resources and run `tools/check_links.py`
- [ ] T192 Replace any remaining `expected/PENDING` files with published reference logs, and any `pending` rows in `docs/targets.md` with measured values (FR-049). Confirm every `boundary_in` artifact is fetchable with a valid checksum (SC-010)
  - *Pending (GPU):* 21 chapters wait for their reference runs; `docs/targets.md` rows stay `pending` until then. `omni fetch` reports unpublished artifacts clearly (quickstart V3).
- [X] T193 Finalize the `README.md` TOC (every chapter row links to a real notebook, summary, and folder), the tracks table with chapter lists, and the leaderboard link. Build the docs site with `uv run zensical build` with no broken links (quickstart V11)
- [X] T194 Run the full quickstart V1–V11 validation, recording results and any deviations in `dev/LOG.md`. Confirm CI is green on Linux/macOS/Windows (SC-011)
  - *Done on a laptop (2026-12-31, `dev/LOG.md`):* V1–V3, V5, V6 and V9 on smoke checkpoints, V7 smoke, V10's CPU parts, V11. GPU steps (V4, the rest of V7, V8, V10) wait for T192.
- [X] T195 Run a constitution compliance review against Principles I–VII for every chapter. Fix violations or record justified exceptions in plan.md Complexity Tracking. Set `last_verified` for every chapter and add a release entry to `CHANGELOG.md`

---

## Dependencies & Execution Order

### Phase dependencies

- **Setup (Phase 1)**: no dependencies.
- **Foundational (Phase 2)**: depends on Setup and **blocks all chapters**.
- **US1 (Phase 3)**: after Phase 2. MVP.
- **US2 (Phase 4)**: after US1 (ch06 builds on the ch04/ch05 modules; ch08 benchmarks vs. ch05).
- **US3 (Phase 5)**: after US2 (needs the `ch06/modern-base` artifact and the ch08 efficiency modules).
- **US4 (Phase 6)**: after US3 (ch17 needs `ch14/speech-in`); ch16 can start right after US2.
- **US6 (Phase 7)**: after US2 (needs `ch06/modern-base`); can run in parallel with US3/US4.
- **US7 (Phase 8)**: ch22 after US6 (reuses the ch11/ch12 eval tasks); ch23 after US4 (serves `ch17/thinker-talker`).
- **US8 (Phase 9)**: ch10 after US2; appendix G any time after Phase 2.
- **US5 (Phase 10)**: after US3, US4, US6, US7, US8. It is P2 but is scheduled last because it integrates everything.
- **US9 (Phase 11)**: any time after Phase 2.
- **Polish (Phase 12)**: after the desired stories. T185/T186 should run as early as possible, before T104/T110/T118/T175 publish artifacts.

### Story dependency graph

```text
Setup → Foundational ─┬─> US1 ─> US2 ─┬─> US3 ─> US4 ─┐
                      │               ├─> US6 ────────┼─> US7 ─┐
                      │               └─> US8 (ch10) ─┘        ├─> US5 (capstone) ─> Polish
                      └─> US9 (anytime)                        ┘
```

### Within each chapter

Tests (marked [P]) → `main.py` (exports) → CLI wiring → `chapter.toml`, configs, exercises,
solutions, bonus → full reference run and artifact publishing → render + verify.

---

## Parallel Examples

### Phase 2

```bash
Task: "T011 tests/core/test_config.py"     Task: "T012 tests/core/test_checkpoint.py"
Task: "T013 tests/core/test_artifacts.py"  Task: "T014 tests/core/test_report.py"
Task: "T020 omni/core/seed.py + device.py" Task: "T021 omni/core/logging.py"
Task: "T036 curriculum/tracks.toml"        Task: "T040 docs/diagram-style.md"
```

### User Story 1

```bash
# tests for several chapters at once (different folders):
Task: "T054 ch01 test_reference.py"  Task: "T058 ch02 test_reference.py"
Task: "T045 ch03 test_reference.py"  Task: "T064 ch04 test_reference.py"
# appendices in parallel with chapters:
Task: "T074 appendix A"  Task: "T075 appendix B"  Task: "T076 appendices D + F"
Task: "T077 appendix C"
```

### After US2: three streams in parallel

```bash
Stream A (US3→US4): T099… → T115…
Stream B (US6):     T129… → T133…
Stream C (US8):     T148… → T154
```

---

## Implementation Strategy

### MVP first (User Story 1)

1. Phase 1 Setup → Phase 2 Foundational (tooling, core, CLI, handbooks).
2. Phase 3 US1 (ch00–ch05 + appendices A, B, D, F).
3. **Stop and validate**: quickstart V1 + V2 on a laptop and on a free cloud GPU.
4. Publish release R1 (the text-LLM-from-scratch course stands on its own).

### Incremental delivery (matches plan.md releases)

R1 US1 → R2 US2 (+ ch10) → R3 US6 → R4 US3 → R5 US4 → R6 US7 + US8 + US5 capstone. Each
release is independently useful, and earlier chapters keep passing CI.

### Parallel team strategy

After US2: Dev A takes perception and speech (US3→US4), Dev B takes post-training (US6) and then
eval (ch22), Dev C takes distributed (ch10) and appendices. Everyone converges on US5.

---

## Notes

- [P] = different files and no dependency on incomplete tasks. Tasks writing the same CLI file
  (`omni/cli/chat.py`: T071, T109, T123) are sequential.
- Never edit generated files (`main.ipynb`, `README.md` inside chapters, `summary.py`, generated
  `omni/**` modules). Edit `main.py` and run `tools/build_chapters.py`.
- Reference runs (T073, T083, T094, T098, T104, T110, T118, T124, T128, T132, T136, T152, T158,
  T163, T167, T175–T177, T180) need GPUs. Each must log to `dev/LOG.md` and publish artifacts with
  checksums.
- Commit after each task or logical group. Stop at each checkpoint to validate the story on its
  own.
