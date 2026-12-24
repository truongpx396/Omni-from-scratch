# Phase 0 Research: Omni-from-Scratch Learning Curriculum

**Date**: 2026-12-24 | **Spec**: [spec.md](./spec.md) | **Plan**: [plan.md](./plan.md)

Each item gives the Decision, the Rationale, and the Alternatives considered. Items marked ⚠️ need a
verification task during implementation (license or number to confirm with a reference run).

---

## A. Language, environment, tooling

### R1. Language and framework versions
- **Decision**: Python 3.12. PyTorch ≥ 2.14, latest stable (2.16.0 verified 2026-12-24),
  locked in `uv.lock`. The core path uses only `torch` (incl. `torch.nn.functional`,
  `torch.distributed`, `torch.compile`) plus `numpy`.
- **Rationale**: 3.12 has the widest wheel coverage (CUDA, MPS, Windows CPU). Plain PyTorch is a
  constitutional requirement (Principle II) and matches LLMs-from-scratch, nanochat, and minimind.
- **Alternatives**: JAX (great for TPUs, less common for learners); Python 3.13 (some wheels
  lag); torchaudio for audio math (most of its functionality was deprecated in 2.9 → we write
  the mel/STFT front-end ourselves, which is also better pedagogy).

### R2. Environment and dependency management
- **Decision**: `uv` with one `pyproject.toml` and `uv.lock`. Core dependencies are always
  installed as project dependencies: torch, numpy, safetensors (checkpoint format), tomli-w,
  jsonschema (report-card validation). Optional dependency groups: `data` (pyarrow,
  huggingface_hub for downloads only), `audio-io` (soundfile), `vision-io` (pillow, av for video
  decode), `serve` (fastapi, uvicorn, websockets), `docs` (zensical, jupytext), `dev` (pytest,
  ruff, jupytext, transformers for reference tests only), `practitioner` (transformers, peft,
  trl: appendix G only).
- **Rationale**: one-command reproducible installs (Principle VI); groups keep the laptop
  install tiny.
- **Alternatives**: pip + requirements.txt (no lockfile); conda/pixi (heavier; pixi is good but
  less familiar).

### R3. Single-source chapters (clarification Q5)
- **Decision**: each chapter's source is `chapters/chNN_slug/main.py` in **Jupytext percent
  format** (`# %%` code cells, `# %% [markdown]` prose cells). A project tool
  `tools/build_chapters.py` renders:
  1. `main.ipynb` (no outputs committed; expected outputs live in markdown "Expected output" cells),
  2. `README.md` (the chapter page, also used by the docs site),
  3. `summary.py` (concatenation of cells tagged `summary`). **Entry-point rule:** the last
     `summary` cell defines `main(argv=None)`. It parses `--config PATH` plus `section.key=value`
     overrides with `omni.core.config.load_config`, may add chapter-specific flags (e.g.,
     `--fit`, `--simulate`), and runs the chapter's end-to-end demo or training at the configured
     size. The renderer appends `if __name__ == "__main__": main()` to `summary.py` only, because
     notebooks also run as `__main__`. Smoke tests run `summary.py --config configs/smoke.toml`.
  4. **library modules**: cells tagged `export=omni/<path>.py` are written, in order, into the
     shared library (nbdev-style "export cells").

  `tools/build_chapters.py --check` regenerates in memory and fails on any diff (CI gate,
  FR-037).
- **Rationale**: one true source for notebook, docs, script, *and* library code. No drift and no
  copy-paste (Principle VII, FR-009). Percent files are plain Python, so diffs, linting, and
  testing work normally, and VS Code/PyCharm run them as notebooks.
- **Alternatives**: hand-maintained notebook + script (LLMs-from-scratch; drift risk); nbdev
  (notebook as source; noisy JSON diffs, heavier tool); Quarto (extra toolchain); separate library
  with equivalence tests (duplication).
- **Extension points (how later chapters extend earlier code)**: owned modules are never edited
  by later chapters, and a module may import only from earlier chapters. So earlier code exposes
  **hooks with no-op defaults**, and later chapters supply implementations:
  - ch05 `omni/train/loop.py` `train(model, data, config, hooks=TrainHooks())`, where
    `TrainHooks` has `wrap_model` (identity), `build_optimizer` (AdamW), `autocast` (null
    context), `compile_model` (identity), `on_step` (no-op).
  - ch08 provides `omni/train/precision.py` (`autocast`, `compile_model`) and
    `omni/train/optim/build.py` (`build_optimizer` for muon+adamw).
  - ch08 also owns `omni/train/hooks.py` with `hooks_from_config(config)`, which builds hooks
    from `precision.*` and `optim.*`. Stage modules from ch11 onward call it, so they need nothing
    from ch10 and stay single-device.
  - ch10 provides `omni/train/distributed/launch.py` with `distributed_hooks(config, base)`. It
    returns `base` with `wrap_model` set for ddp/fsdp/fsdp+ep. ch10's own configs and the ch24
    speedrun (pro tier) call it on top of `hooks_from_config`.

  Earlier stages (ch05–ch09) pass their hooks explicitly. The inference engine (ch23) follows the
  same rule from the other side: it quantizes models and adds draft models by wrapping or
  replacing modules of earlier chapters' models at load time. It never edits their files.
- **Ownership rule**: each library module is owned by exactly one chapter (the one whose export
  cells write it). Later chapters add new modules (e.g., `omni/nn/modern/rope.py`) and never edit
  earlier chapters' modules. `tools/check_chapters.py` enforces this.

### R4. Documentation site
- **Decision**: **Zensical** (MIT; successor to Material for MkDocs by the same team), reading
  generated chapter `README.md` files plus `docs/`. Mermaid diagrams inline. Config kept
  Material-compatible so falling back to `mkdocs-material` 9.7 is a one-line change.
- **Rationale**: Material for MkDocs entered maintenance mode (feature freeze at 9.7.0, Nov 2025),
  and new development moved to Zensical. FareedKhan's repo uses the MkDocs family; this keeps that
  pattern on a maintained tool.
- **Alternatives**: mkdocs-material (frozen); Sphinx + MyST-NB (powerful, steeper);
  Docusaurus (JS toolchain).

### R5. Config system
- **Decision**: TOML config files (stdlib `tomllib`) loaded into typed Python dataclasses, with
  CLI overrides `key.sub=value` (validated by type). Every stage has `smoke.toml` and
  `full.toml`. The capstone adds `baseline.toml`, `pro.toml`, and `all_from_scratch.toml`.
- **Rationale**: TOML allows comments (learners read configs as documentation), needs no extra
  dependency, and typed dataclasses catch typos (FareedKhan's typed-config pattern + nanochat's
  CLI overrides).
- **Alternatives**: JSON (no comments); YAML + Hydra/OmegaConf (powerful but magic, extra
  dependency); argparse-only (configs not saved as files).

### R6. Testing strategy
- **Decision**: `pytest` with markers `smoke`, `gpu`, `multigpu`, `slow`, `net` (needs
  download). Four mandatory test types per chapter (Principle IV):
  1. **Reference tests**: compare to PyTorch built-ins (e.g., `F.scaled_dot_product_attention`,
     `nn.MultiheadAttention`), to hand-computed values, or to Hugging Face `transformers`
     reference models (dev-only dependency) within tolerance.
  2. **Equivalence tests**: efficient vs. simple versions (e.g., KV-cache decode == full forward).
  3. **Overfit-one-batch** test for every trainer.
  4. **Smoke-run** test that executes `summary.py` with `smoke.toml` and checks the expected
     outputs (e.g., loss decreases, shapes, report fields).
- **Rationale**: catches the silent ML bugs that "just train worse". Fast tests on CPU keep CI
  cheap.
- **Alternatives**: notebook execution tests only (nbval; slow, flaky).

### R7. CI and hardware coverage
- **Decision**: GitHub Actions.
  - `ci.yml` on every PR: ruff lint, `build_chapters --check`, `check_chapters` (anatomy +
    ownership + licenses), `pytest -m "not gpu and not multigpu and not net"`, and smoke runs on
    ubuntu, macos (arm64), and windows, on CPU.
  - `docs.yml`: build + deploy the site.
  - `gpu-nightly.yml` (optional; self-hosted or rented runner): `-m gpu` tests and short full-run
    sanity checks.
  - Speedrun reference runs are manual and logged in `dev/LOG.md`.
- **Rationale**: meets FR-037/SC-011 at zero cost for the CPU parts; GPU checks are opt-in.
- **Alternatives**: GPU on every PR (expensive); CPU only (misses CUDA-only regressions).

---

## B. Model and training design

### R8. Capstone architecture (clarifications Q1, Q3)
- **Decision**: a **Thinker–Talker** omni model.
  - **Thinker**: decoder-only transformer, trained from scratch, with RoPE, RMSNorm, SwiGLU, GQA,
    and QK-norm. Dense ~0.2B for the baseline tier; MoE ~0.8B total / ~0.2B active for the pro
    tier (same code, config switch).
  - **Perception**: reused small encoders + from-scratch **connectors** (2-layer MLP projectors
    with token compression: pixel-shuffle for images, strided pooling for audio). Default
    encoders: SigLIP2-base for vision, a Whisper-base-class encoder for audio. ⚠️ confirm license
    and version.
  - **Positions**: time-aligned multimodal RoPE (TMRoPE-style: temporal/height/width ids) so audio
    and video frames interleave by time (chapter 15).
  - **Talker**: a small transformer (~40M baseline / ~120M pro) conditioned on the Thinker's hidden
    states, predicting speech-codec tokens with a **delay pattern** over 8 codebooks at
    12.5 Hz. The depth-transformer variant (Moshi/Qwen3-Omni MTP style) is taught as a chapter 17
    bonus.
  - **Codec**: reused **Mimi** (12.5 Hz, Kyutai) by default. ⚠️ confirm weight license (believed
    CC-BY 4.0). Chapter 16 trains a from-scratch RVQ codec, used by `all_from_scratch.toml`.
- **Rationale**: Thinker–Talker is the dominant open omni design (Qwen2.5/3-Omni, MiniCPM-o) and
  separates reasoning from speaking, which is easy to teach and to stream. The delay pattern is the
  simplest multi-codebook scheme that streams.
- **Alternatives**: single-stream interleaved text+speech tokens (GLM-4-Voice/Mini-Omni; simpler,
  worse text quality at small scale); Moshi multi-stream (taught in chapter 18 for full duplex);
  native early fusion from scratch with all encoders trained (Chameleon/BAGEL; too costly for the
  baseline tier, available via `all_from_scratch.toml`).

### R9. Duplex behavior in the capstone
- **Decision**: the capstone demo ships **streaming half-duplex with barge-in** (voice-activity
  detection stops playback and starts a new turn). The **full-duplex** Moshi-style model is built in
  chapter 18 and available as an optional capstone config (`duplex.toml`).
- **Rationale**: half-duplex + barge-in reliably meets the < 1 s first-audio target (SC-005) at the
  baseline scale. Full duplex needs dialogue data with overlaps and is riskier at 0.2B.
- **Alternatives**: full duplex as default (higher risk of failing the baseline tier).

### R10. Image generation add-on
- **Decision**: chapter 19 builds both (a) autoregressive generation over discrete VQ tokens and
  (b) a **flow-matching head** on the shared backbone (Transfusion-lite) over a tiny VAE latent
  (64×64 images, 8×8×4 latent). The capstone add-on (`imagegen.toml`) uses (b).
- **Rationale**: (b) gives better quality per FLOP at small scale and matches BAGEL/Show-o2
  direction; (a) is the simplest to understand and reuses the LM loss.
- **Alternatives**: external diffusion decoder (NExT-GPT style; not "inside the model").

### R11. Training curriculum and budgets (clarification Q2)
- **Decision**: staged pipeline, the same for both tiers (estimates; ⚠️ fixed by reference runs):

  | Stage | What trains | Baseline (1×24 GB, ≤24 h) | Pro (8×H100, ≤8 h) |
  |---|---|---|---|
  | S0 Tokenizer | BPE 32k (text) | 10 min | 10 min |
  | S1 Text pretrain | Thinker | ~10 h, ~2B tokens | ~4 h, ~9B tokens |
  | S2 Modality alignment | connectors only (encoders + Thinker frozen) | ~2 h | ~0.5 h |
  | S3 Joint omni pretrain | Thinker + connectors | ~5 h | ~1.5 h |
  | S4 Omni SFT | Thinker + connectors | ~3 h | ~1 h |
  | S5 Talker | Talker (Thinker frozen) | ~3 h | ~0.75 h |
  | S6 Eval + report card | — | ~0.5 h | ~0.25 h |

  Throughput assumptions: ~60k tok/s for 0.2B on a 24 GB Ada/Ampere GPU with bf16 +
  compile + fused attention; ~80k tok/s/GPU for the pro MoE on H100.
- **Rationale**: freeze-then-unfreeze staging is the standard recipe (LLaVA, Qwen-Omni, MiniMind-O).
  Each stage is a resumable checkpoint, which doubles as a chapter boundary artifact.
- **Alternatives**: single joint stage from scratch (unstable, more expensive).

### R12. Optimizers and efficiency stack
- **Decision**:
  - **Optimizers**: AdamW (fused) for embeddings, norms, and heads; **Muon** for 2-D hidden
    matrices (modded-nanogpt/nanochat pattern).
  - **Efficiency**: bf16 autocast, `F.scaled_dot_product_attention` (FlashAttention backend),
    `torch.compile`, gradient checkpointing and accumulation, sequence packing with document
    masks, and FP8 matmuls on H100 in the pro tier (bonus; labeled third-party kernel use).
  - **From-scratch kernels**: one Triton kernel lesson as a chapter 08 bonus (fused RMSNorm), on
    GPU only.
- **Rationale**: largest measured wins per line of code; matches SC-006 (≥ 3× over naive).
- **Alternatives**: DeepSpeed/Megatron (hide the lessons; referenced in scale-up notes).

### R13. Distributed training
- **Decision**: chapter 10 implements DDP and FSDP2 (`fully_shard`) runnable on 2–8 GPUs. Tensor,
  pipeline, context, and expert parallelism are built as minimal picotron-style examples that also
  run on CPU with `gloo` and simulated ranks, so learners without GPUs can step through them. The
  pro tier uses FSDP2 + expert parallel for MoE.
- **Rationale**: real code plus CPU-simulable walkthroughs satisfies FR-023 for every learner.
- **Alternatives**: explanation-only (fails "runnable").

### R14. Post-training
- **Decision**: hand-written SFT (chat template with modality placeholders), LoRA, DPO, and GRPO
  (with Dr. GRPO/DAPO notes) using the project's own KV-cache inference engine for rollouts. A
  reward model is a chapter 12 bonus. Practitioner equivalents (TRL/verl/ms-swift) appear in
  appendix G only.
- **Rationale**: Principle II; mirrors FareedKhan's hand-written post-training.

### R15. Evaluation
- **Decision**: own harness `omni/eval` with nanochat-style task modules:
  - **text**: a CORE-like multiple-choice subset, GSM8K-mini, HumanEval-mini;
  - **vision**: small VQA/captioning sets;
  - **speech in**: WER on LibriSpeech test-clean subset (own edit-distance WER);
  - **speech out**: intelligibility (ASR-WER of generated speech, using the reused audio encoder +
    our ASR head, labeled), plus first-audio latency;
  - **omni**: small audio-visual QA set;
  - **hygiene**: contamination n-gram check.

  Comparison to lm-evaluation-harness/lmms-eval is a chapter 22 bonus.
- **Rationale**: one command, one report card (FR-031). Small subsets keep evals inside budgets.

### R16. Inference, quantization, serving
- **Decision**: own engine (KV cache, batched decode, streaming generators for text and codec
  frames, speculative decoding with a small draft model). Hand-written int8 weight-only and int4
  group-wise quantization. Local server: FastAPI + WebSocket (audio frames in/out, images via
  upload) with a single static HTML/JS demo page. Laptop inference runs on CPU/MPS.
- **Rationale**: from-scratch engine teaches the latency path end to end. FastAPI is the smallest
  well-known way to get WebSockets (justified in Complexity Tracking).
- **Alternatives**: Gradio (heavy, hides streaming); vLLM-Omni (referenced as the production
  path in scale-up notes).

---

## C. Data (all openly licensed; ⚠️ each license verified in the dataset card task)

### R17. Datasets per stage
| Stage | Default | Smoke sample (bundled) |
|---|---|---|
| Text pretrain | FineWeb-Edu (sample-10BT shards) | 5 MB text |
| Text SFT | SmolTalk-style open chat data | 200 dialogues |
| Image–text align/SFT | FineVision subset + open captioning set | 50 images |
| Audio–text (ASR/align) | LibriSpeech + LibriTTS-R (CC BY 4.0) | 30 clips |
| Speech instruction (S4/S5) | Spoken versions of text instructions synthesized with an open, permissively licensed TTS, plus InstructS2S-200K / VoiceAssistant-400K if licenses allow | 20 pairs |
| Video/AV QA | small openly licensed AV-QA subset ⚠️ | 5 short clips |
| Duplex (ch18) | Fisher-like overlap data is not open → synthesize overlapping dialogues from TTS + turn-taking scripts | 5 dialogues |
| Second language (FR-043) | **Spanish**: FineWeb-2 (es) + Multilingual LibriSpeech (es, CC BY 4.0) + Common Voice (es, CC0) | small sample |

- **Rationale**: open licenses, streaming-friendly shards, and sizes that fit the budgets. Spanish is
  chosen as the worked second language because it has fully open text and speech data (CC BY 4.0 /
  CC0) at scale. The recipe is language-agnostic.
- **Alternatives**: Emilia (much larger, but most of it is CC BY-NC; offered as an optional
  non-commercial alternative); Chinese as second language (great data, but key corpora have
  restrictive licenses).

### R18. Hosting boundary artifacts
- **Decision**: boundary checkpoints and processed datasets are published to a project-owned
  Hugging Face Hub organization, with SHA-256 checksums in a manifest. Learners fetch them via
  `omni fetch <artifact-id>`. Mirrors are allowed (manifest lists URLs).
- **Rationale**: free hosting for large files with resumable downloads; aligns with FR-004/SC-010.
- **Alternatives**: Git LFS (bandwidth limits); cloud buckets (cost).

---

## D. Learning experience

### R19. Chapter anatomy and voice
- **Decision**: fixed template (see [contracts/chapter-anatomy.md](./contracts/chapter-anatomy.md)).
  Prose style: second person, short sentences, every term defined on first use. Shared diagram
  color code (FareedKhan pattern) as Mermaid `classDef`s:

  | Color | Meaning |
  |---|---|
  | green | raw data |
  | teal | stored/tokenized data |
  | blue | processing step |
  | yellow | model/training step |
  | orange | RL/reward |
  | red | loss |
  | grey | checkpoint |
  | purple | output/eval |
- **Rationale**: consistency lowers cognitive load (Principle I).

### R20. Pilot testing for SC-001, SC-008, SC-009, SC-013
- **Decision**: each chapter page ends with a 4-question feedback form (clarity 1–5, exercise
  completion, time spent, how often you had to re-read a paragraph), linked to a GitHub
  Discussions category. Chapter 20 adds a short comprehension quiz. Each release is piloted with
  at least 10 learners per Part, and results are summarized in `dev/LOG.md`.
- **Rationale**: the success criteria need measurement without collecting personal data. A
  minimum sample size makes the percentages comparable between releases.

### R21. Leaderboard
- **Decision**: `leaderboard/entries/*.json` validated against
  [contracts/report-card.schema.json](./contracts/report-card.schema.json) in CI. `LEADERBOARD.md`
  is generated and grouped by tier.
- **Rationale**: nanochat-style public comparison (FR-014) with machine-checkable entries.

---

## Resolved unknowns

All Technical Context items are resolved. Open verification tasks (⚠️) are implementation tasks,
not design unknowns: encoder/codec/dataset license confirmation, and replacing estimated budgets
with reference-run numbers.
