# Implementation Plan: Omni-from-Scratch Learning Curriculum

**Branch**: `main` (feature id `001-omni-learning-curriculum`) | **Date**: 2026-12-24 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/001-omni-learning-curriculum/spec.md`

## Summary

Build a numbered, single-source curriculum (25 chapters + 7 appendices) and a companion library
`omni/`. Together they take a learner from basic Python to training an efficient Thinker–Talker
omni model: text, image, audio, and video in; text and streaming speech out.

Each chapter is one Jupytext percent-format source (`main.py`). It is rendered into a notebook, a
docs page, and a summary script, and its export cells write the shared library, so nothing is
copy-pasted and nothing drifts.

Every stage has a laptop smoke config (< 10 min) and a full config. The capstone runs through one
`omni speedrun` command in two tiers: baseline (1×24 GB, ≤ 24 h or ≤ $50, ~0.2B) and pro
(8×H100, ≤ 8 h or ≤ $300, ~0.8B MoE). It produces a schema-validated report card for a public
leaderboard.

The core is plain PyTorch and hand-written (tokenizers, transformer, Muon, FSDP, SFT, DPO, GRPO,
Talker, inference engine, quantization). Only the vision encoder, the audio encoder, and the speech
codec may be reused, and each has a from-scratch alternative. Details: [research.md](./research.md).

## Technical Context

**Language/Version**: Python 3.12

**Primary Dependencies**:
- core (always installed): PyTorch ≥ 2.14, latest stable locked (2.16.0 verified 2026-12-24), numpy, safetensors, tomli-w, jsonschema;
- data: pyarrow, huggingface_hub (downloads only);
- I/O: soundfile, pillow, av;
- serve: fastapi, uvicorn, websockets;
- docs: zensical, jupytext;
- dev: pytest, ruff, jsonschema, transformers (reference tests only);
- practitioner appendix only: transformers, peft, trl.

**Storage**: files only. TOML configs, safetensors checkpoints, Parquet/NumPy token shards, JSONL
logs, JSON report cards. Large artifacts are hosted on a Hugging Face Hub org with SHA-256
manifest.

**Testing**: pytest with markers `smoke`, `gpu`, `multigpu`, `slow`, `net`. Four mandatory test
kinds per chapter: reference, equivalence, overfit-one-batch, smoke run.

**Target Platform**: Linux, macOS (arm64, MPS), Windows on CPU for smoke runs and tests; Linux +
CUDA for full runs (24 GB GPU baseline; 8×H100 pro).

**Project Type**: educational monorepo. Curriculum content (chapters, docs) + Python library
(`omni/`) + CLI (`omni`) + maintainer tooling (`tools/`).

**Performance Goals**:
- smoke run per chapter < 10 min on a laptop CPU; speedrun smoke < 30 min;
- baseline capstone ≤ 24 h / ≤ $50; pro ≤ 8 h / ≤ $300;
- first spoken audio < 1 s on a 24 GB GPU;
- efficiency chapter ≥ 3× throughput over naive;
- scaling-law prediction within 5%.

**Constraints**:
- plain-PyTorch core path;
- only three reusable pretrained components;
- open licenses only;
- no voice-cloning features;
- CPU-runnable fallbacks for every chapter;
- bundled smoke samples ≤ 20 MB total.

**Scale/Scope**:
- 25 chapters (00–24) + 7 appendices + ~40 bonus topics;
- ~60 library modules;
- 4 learning tracks; 3 capstone tiers (smoke/baseline/pro) + all-from-scratch, duplex,
  imagegen, and second-language (Spanish) add-ons.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Gate | Pre-research | Post-design | Evidence |
|---|---|---|---|---|
| I. Learner-First Clarity (v1.1.0) | Concept order, expected outputs, pitfalls and scale-up boxes, glossary, automated readability, pilot chapter | ✅ | ✅ | [chapter-anatomy.md](./contracts/chapter-anatomy.md) required sections + readability rules; `tools/readability.py`; R19 voice + diagram code; ch03 pilot |
| II. Honest From-Scratch | Plain-PyTorch core; only 3 reusable components with alternatives; labeled | ✅ | ✅ | R1, R8, R14; component registry (data-model §8); `all_from_scratch.toml`; `♻️ Reused component` callout |
| III. Runs Small, Scales Clearly | Smoke < 10 min; full configs state hardware; 2 capstone tiers; boundary artifacts; CPU fallbacks | ✅ | ✅ | R5, R11, R18; `compute.smoke` validation; artifact manifest contract |
| IV. Test Against a Reference | 4 test kinds; 3-OS CI; no merge on failure | ✅ | ✅ | R6, R7; anatomy `tests/` layout |
| V. Measure, Then Optimize | Benchmarks for every technique; profile first; ranges | ✅ | ✅ | `omni bench`; R12; reference logs as ranges |
| VI. Reproducible by Default | Seeds, lockfile, TOML single source, reference logs, dataset cards, one-command speedrun + report card | ✅ | ✅ | R2, R5, R21; report-card schema; data-model §3, §6, §9 |
| VII. Simple, Hackable, Single-Source | One source per chapter; generated views; drift check; module ownership; justified deps | ✅ | ✅ | R3 (export cells + ownership), R4; Complexity Tracking below |
| Constraints: licenses & responsible use | Open data; NC never default; no voice upload | ✅ | ✅ | R17 (Emilia NC optional only); serving-api voices rule |

**Result**: PASS. The extra dependencies beyond plain PyTorch are justified in Complexity Tracking.

## Project Structure

### Documentation (this feature)

```text
specs/001-omni-learning-curriculum/
├── spec.md
├── plan.md              # this file
├── research.md          # Phase 0
├── data-model.md        # Phase 1
├── quickstart.md        # Phase 1
├── contracts/           # Phase 1
│   ├── cli.md
│   ├── chapter-anatomy.md
│   ├── config-schema.md
│   ├── report-card.schema.json
│   ├── artifact-manifest.md
│   └── serving-api.md
├── checklists/requirements.md
└── tasks.md             # Phase 2 (/speckit-tasks; not created here)
```

### Source Code (repository root)

```text
README.md                      # table of contents: chapter → notebook | summary | folder (rasbt style)
CONTRIBUTING.md  CHANGELOG.md  LEADERBOARD.md (generated)  LICENSE
pyproject.toml  uv.lock  zensical.toml
setup/                         # install guides per OS, free cloud notebook guide, `omni doctor` docs
curriculum/tracks.toml         # 4 learning tracks

chapters/
├── ch00_setup/
├── ch01_autograd/             # tensors, micrograd-style autodiff, training loop, debugging
├── ch02_tokenization/         # BPE from scratch
├── ch03_attention/
├── ch04_gpt/
├── ch05_pretraining/
├── ch06_modern_arch/          # RoPE, RMSNorm, SwiGLU, GQA, MLA, MoE, KV cache, QK-norm
├── ch07_data/                 # filter, dedup, decontaminate, mix, pack
├── ch08_efficiency/           # bf16/fp8, SDPA, compile, checkpointing, Muon, profiling (+bonus Triton)
├── ch09_scaling/
├── ch10_distributed/          # DDP, FSDP2, TP/PP/CP/EP (CPU-simulable)
├── ch11_sft_lora/
├── ch12_pref_rl/              # reward model (bonus), DPO, GRPO
├── ch13_vision/               # ViT-tiny from scratch + reused encoder, projector, VLM
├── ch14_audio/                # mel front-end, audio encoder, ASR, speech-in LM
├── ch15_video/                # frame sampling, TMRoPE, AV-QA
├── ch16_tokenizers_vq_codec/  # VQ image tokenizer, RVQ speech codec from scratch
├── ch17_speech_out/           # Talker (delay pattern; bonus depth transformer), streaming
├── ch18_duplex/               # half-duplex baseline + Moshi-style full duplex
├── ch19_imagegen/             # AR over VQ vs. flow-matching head
├── ch20_omni/                 # fusion designs, staged curriculum, data balancing
├── ch21_omni_posttrain/       # multimodal + spoken SFT/DPO/GRPO, safety
├── ch22_eval/
├── ch23_inference_serving/    # engine, streaming, speculative, int8/int4, server + demo
└── ch24_capstone/             # speedrun walkthrough, report card, leaderboard
    (each follows contracts/chapter-anatomy.md)

appendix/
├── A_pytorch_primer/  B_math/  C_references/ (→ docs/resources.md)
├── D_troubleshooting/  E_hardware_cost/  F_glossary/
└── G_practitioner_finetune_open_omni/       # only place with transformers/peft/trl
    (each appendix with code follows the chapter anatomy)

omni/                          # shared library: GENERATED from chapter export cells (except cli/, core/)
├── cli/                       # `omni` dispatcher + subcommands (hand-written, owned by ch00/ch24)
├── core/                      # config, seed, device, logging, checkpoint, artifacts, estimate, report
├── autograd/                  # ch01
├── tokenizers/                # bpe (ch02), vq + rvq_codec (ch16)
├── nn/                        # attention (ch03), gpt (ch04), modern/* (ch06)
├── data/                      # text loader (ch05), pipeline/* (ch07), multimodal (ch13–15)
├── train/                     # loop with TrainHooks + schedules (ch05), precision + optim + hooks.py (ch08), distributed (ch10), sft/lora (ch11), dpo/grpo (ch12)
├── bench/                     # benchmark harness (ch08)
├── scaling/                   # ch09
├── vision/                    # ch13
├── audio/                     # mel, encoder, asr (ch14); talker (ch17); duplex (ch18)
├── video/                     # ch15
├── imagegen/                  # ch19
├── omni_model/                # thinker assembly, curriculum stages (ch20), posttrain (ch21)
├── eval/                      # harness + tasks/ (ch22)
├── infer/                     # engine, streaming, speculative, quant, server (ch23)
├── speedrun/                  # stage orchestration S0–S6 (ch24)
└── components.toml            # reused-component registry

speedrun/configs/              # smoke.toml baseline.toml pro.toml all_from_scratch.toml duplex.toml imagegen.toml spanish.toml
artifacts/manifest.toml        # boundary artifacts
data/cards/  data/samples/     # dataset cards; bundled smoke samples (≤ 20 MB)
docs/                          # index, roadmap, how-to-use, style-guide, patterns-and-practices, glossary,
                               # troubleshooting, hardware-and-cost, diagram-style, contributing-a-chapter,
                               # targets (FR-049), resources.md (exists)
leaderboard/entries/           # submitted report cards (JSON)
dev/LOG.md                     # experiment log (nanochat pattern)
templates/chapter/             # scaffold used by tools/new_chapter.py
tools/                         # build_chapters.py, check_chapters.py, readability.py, new_chapter.py,
                               # check_links.py, build_leaderboard.py
tests/                         # cross-chapter tests: tooling, CLI, schema, speedrun smoke
.github/workflows/             # ci.yml (3 OS CPU), docs.yml, gpu-nightly.yml (optional), links.yml (monthly),
                               # maintenance.yml (monthly: dependency upgrade test + chapter staleness)
```

**Extension points** (research R3): later chapters change earlier behavior only through hooks with
no-op defaults, e.g. `TrainHooks` in ch05's `omni/train/loop.py`, filled by ch08 (precision,
optimizer; `hooks_from_config`) and ch10 (`distributed_hooks`, used by ch10 and the speedrun). Owned modules are never edited by later chapters.

**Structure Decision**: a single-project monorepo. `chapters/` holds the learning content (each
chapter is the single source). `omni/` is the shared library mostly generated from chapter export
cells, plus small hand-written `cli/` and `core/` packages. This combines:

- LLMs-from-scratch's chapter folders and reusable package;
- nanochat's flat, hackable modules, `speedrun` entry point, and `dev/LOG.md`;
- FareedKhan's per-stage configs with smoke variants and per-stage docs;
- minimind's trainer-per-stage, mapped to `omni train <stage>`.

### Delivery phases (independently releasable, aligned to spec priorities)

| Release | Content | User stories |
|---|---|---|
| R0 Foundation | tooling (build/check/readability/new_chapter), `omni/core`, CLI skeleton, CI, docs site, templates, `docs/` handbooks + roadmap, pilot ch03 | US9, US1 (pilot) |
| R1 Text MVP | ch00–ch02, ch04–ch05, appendices A/B/C/D/F | **US1 (MVP)** |
| R2 Efficient backbone | ch06–ch10 | US2, US8 (part) |
| R3 Assistant | ch11–ch12 | US6 (text) |
| R4 Perception | ch13–ch15 | US3 |
| R5 Speech | ch16–ch18 | US4 |
| R6 Omni + capstone | ch19–ch24, speedrun tiers, leaderboard, appendix E/G, Spanish recipe | US5, US6 (omni), US7, US8 |

## Complexity Tracking

> Dependencies and mechanisms beyond the "plain PyTorch, simplest thing" default (Principle VII).

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| Custom `build_chapters.py` with export cells (nbdev-like) | Delivers one source for notebook + docs + summary + library (Q5, FR-009) | Hand-synced copies drift; nbdev adds a heavier toolchain and JSON-notebook sources |
| `jupytext` + `zensical` (docs group) | Rendering percent files and the website | Writing our own notebook/site renderer is more code to learn and maintain |
| `fastapi` + `uvicorn` + `websockets` (serve group) | Streaming audio over WebSocket for the demo (US4, US7) | `http.server` lacks WebSockets; Gradio hides the streaming path we want to teach |
| `huggingface_hub` + `pyarrow` (data group) | Resumable downloads of large shards; Parquet datasets | Hand-written HTTP + Parquet parsing is off-topic and fragile |
| Full-run reference logs pending for 21 of 27 chapters (Principles V, VI; compliance review 2026-12-31) | The full runs need GPUs (one 24 GB GPU, or 8×H100 for the pro tier) that the maintainers have not run yet; each chapter has `expected/PENDING` naming the task, the owner, the hardware and the exact command | Publishing guessed numbers would break Principle V; dropping the full configs would remove the scale-up path (Principle III). Laptop smoke results are measured and recorded in every `expected/outputs.md` |
| `transformers` in dev tests | Numerical reference models for tests (Principle IV) | Hand-computing references for full models is impractical. Dev-only, never imported by `omni/` |
| FP8 matmuls via a third-party kernel path (pro tier bonus) | H100 FP8 efficiency lesson | Writing FP8 GEMMs from scratch is beyond scope. Labeled, optional, pro tier only |
| Two config layers (`extends`, one level) | Smoke/full/tier variants without duplication | Flat copies duplicate 90% of settings and drift |
