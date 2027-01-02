# Changelog

All notable changes to the curriculum, its code, and its environment are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **A menu in every notebook:** previous chapter, exercises and next chapter at the top and the
  bottom, and a folded list of all chapters, with Colab and Kaggle links. `tools/build_chapters.py`
  builds it from each `chapter.toml`, and `tools/new_chapter.py` adds a new chapter to every menu.
- **How long each chapter takes, in one place:** `study_hours` in every `chapter.toml` (your time:
  reading, running the cells, the exercises) is kept apart from machine time. Each "At a glance"
  table now has three generated rows. **Your time** gives the study hours. **Runs on** says
  whether the notebook needs a free Colab or Kaggle GPU, and gives the smoke run. **Full run**
  gives the optional full run on a rented 24 GB GPU (RTX 4090, or L4 and A10G with prices) and
  on a free T4, or says to rent a GPU when a run would need more than Kaggle's weekly hours. The
  README table of contents has a time column. The roadmap's chapter table and a weekly pace table
  are generated, so `build_chapters.py --check` catches drift.

## [0.1.0] - 2026-12-31

The first complete release: all 25 chapters (00–24) and appendices A–G run on a laptop, from a
first tensor to a tiny omni model trained by one command. The GPU reference runs are pending; each
chapter's `expected/PENDING` names the task, the hardware and the command.

### Added

- **Cloud notebooks that work on Colab and Kaggle (#14):** every notebook, chapters and exercises,
  was run on Colab's free T4 GPU. Chapter code trains on the GPU when there is one (`DEVICE`,
  overridden by `OMNI_DEVICE`). Each chapter says which runtime it needs (`compute.notebook`), so
  free GPU hours go only to notebooks that train. `KEEP_RUNS_ON_DRIVE = True` keeps checkpoints in
  Google Drive, and `--resume auto` continues them in a new session. Diagrams are embedded
  pictures, the Exercises section opens the exercises notebook in one click, and Python 3.11 to
  3.13 are supported (Kaggle runs 3.11, Colab 3.13).
- **Feedback form:** a 4-question GitHub Discussions form (clarity, exercises, time, re-reading),
  linked from every chapter, and the pilot-testing protocol for SC-001, SC-008, SC-009 and SC-013
  in `dev/LOG.md`.
- **Glossary:** 95 new entries, so every bold term in every chapter is defined, and a check
  (`check_chapters` rule o) that keeps it that way; a check (rule n) for the feedback link.
- `docs/patterns-and-practices.md` links each practice to the chapter sections that show it.
- README: chapter lists for every learning track, and a quick start that runs the whole pipeline.
- **Contributor guide:** `CONTRIBUTING.md` (setup, the chapter anatomy, single-source rules,
  module ownership, test kinds, the Definition of Done, style, licenses, responsible use, bonus
  topics); a pull request template with the Definition of Done and a check against the
  constitution's seven principles; issue templates for bugs, chapter proposals and content errors;
  `docs/contributing-a-chapter.md`, a walkthrough from `tools/new_chapter.py` to a passing pull
  request; and a test that a new chapter names what it is missing and passes once complete.
- **Chapter 19 (generating images inside the model):** two ways to draw from a language model:
  autoregressive codes from Chapter 16's VQ tokenizer, and a tiny VAE with a flow-matching head on
  the shared backbone, sampled with Euler steps and classifier-free guidance. A colour-and-position
  faithfulness score (a blank image scores 52%), a quality-per-FLOP comparison and the `imagegen`
  stage.
- **Chapter 20 (unified omni architecture):** the design space and a decision guide by budget; one
  Thinker that reads text, images, audio and video (multimodal RoPE when positions are given); a
  mixture-of-transformers option that equals the shared model at the start; the S1–S5 curriculum
  with freezing; a modality-balancing sampler; the `omni_pretrain` stage; a 10-question quiz.
- **Chapter 21 (omni post-training and safety):** a multimodal chat template with spoken turns,
  a mixed-modality collator with loss masking, omni SFT, verifiable rewards for GRPO, a
  text-regression guard and the `safety-mini` refusal eval; the `omni_sft` stage.
- **Chapter 24 (capstone, the omni speedrun):** stages S0–S6 from tokenizer to report card with
  resume and per-stage time and cost; tiers (`smoke`, `baseline`, `pro`) that differ only in their
  config; the all-from-scratch mode; the `imagegen` and `duplex` add-ons; a bonus recipe for adding
  a language, with a Spanish worked example.
- `omni speedrun` and `omni submit`; `tools/build_leaderboard.py` writes `LEADERBOARD.md`, and CI
  checks every leaderboard entry. A weekly workflow runs the slow smoke speedrun.
- Data cards: `tone-speech-synthetic`, `safety-mini`, `omni-instruct-mix`, `fineweb2-es`,
  `mls-es`, `commonvoice-es`; samples for safety, omni instructions and Spanish text.

- **Chapter 10 (multi-GPU and distributed training):** the four collectives; data parallelism
  with gradient hooks; FSDP2 with checkpoint-gathering hooks, so Chapter 05's unchanged loop saves
  sharded models; tensor (column/row parallel with Megatron-style autograd functions), pipeline
  (1F1B), context (ring attention with online softmax) and expert (all-to-all over Chapter 06's
  MoE) parallelism. Every strategy is checked against one process on 2 and 4 simulated CPU ranks.
- `omni train --simulate N` (N CPU processes joined by gloo); under `torchrun`, a config with
  `parallel.strategy = "ddp"` or `"fsdp"` trains as one rank; `distributed_hooks(config, base)`.
- **Appendix E** (hardware and cost, worked examples with `omni plan`) and an expanded
  `docs/hardware-and-cost.md`.
- **Appendix G** (practitioner path): build or fine-tune, then LoRA with peft and fine-tuning with
  trl on spoken-instruction transcripts, measured before and after.

- **Part V chapters 22–23:** 22 (evaluation done right) and 23 (inference, quantization and
  serving), with tests, exercises, solutions, configs, expected outputs and bonus notes.
  - ch22: a harness that loads any checkpoint, finds its kind and runs only the tasks that fit:
    `core-mini` (multiple choice by likelihood), `humaneval-mini` (code run in an isolated,
    time-limited process), `vqa-mini` with CIDEr-lite, `wer-librispeech-mini`,
    `tts-intelligibility` (with the recognizer's own floor on clean speech), `avqa-mini`, plus the
    chat tasks of chapters 11–12; latency and memory; a contamination check; `eval.json`,
    `report.md` and schema-checked `report.json`.
  - ch23: batched decoding with left padding and a padding mask (identical to one prompt at a time,
    10x throughput at batch 16 on a laptop), a batcher, streamed text-then-audio events,
    speculative decoding with an early-exit draft (identical output), int8 and group-wise int4
    weight-only quantization, and a FastAPI server with a demo page, barge-in and local-only
    binding.
- Commands: `omni eval`, `omni serve` (`--quant`, a `--duplex` flag that explains it is not
  served yet), `omni quantize`.
- Data cards `core-mini` and `humaneval-mini`, and 40 multiple-choice items.
- `fastapi` and `httpx` in the dev group, so CI runs the server tests.

### Changed

- Dataset cards `avqa-sub` and `finevision-sub`: licenses checked against their sources (an
  ACM-style personal and classroom notice; per-subset licenses), both still non-commercial and
  never defaults.
- Bold is used only for new terms; emphasis is now italic.
- Every chapter re-verified on 2026-12-31 (`last_verified`).

### Fixed

- Found on Colab's T4 (#14): Appendix G crashed in bf16 (now only on GPUs that have it); Chapter
  10's FSDP round trip segfaulted on any machine with a GPU (the mesh now follows the backend);
  Chapters 22 and 23 and two exercises notebooks stopped on `__file__`; notebooks trained on the
  CPU even with a GPU attached.
- `simulate` (Chapter 10) stops at once when a rank crashes, instead of waiting out its timeout.
- Chapter 21's refusals now hold on phrasings never seen in training: it trains on seven
  phrasings instead of three (safety 87–100% over four seeds, up from 63–87%).
- Outdated commands in the quickstart; a broken resource link (MINT-1T).
- Quick (smoke-mode) notebook runs of chapters 13–18 saved over the shared `runs/*-smoke`
  checkpoints with 20- to 60-step models, so later chapters evaluated half-trained models. They now
  save under `*-quick` names.

- **Part II chapters 11–12 (release R3):** 11 (instruction tuning and LoRA) and 12 (preferences
  and reinforcement learning). Each has tests, exercises, solutions, configs, expected outputs and
  bonus notes, and every smoke run learns on a laptop:
  - fine-tuning lifts Chapter 06's small model from 0% to 88% on a mini instruction-following eval;
    LoRA reaches 82% to 83% training 2% to 6% of the weights;
  - on made-up math problems in GSM8K's format, GRPO raises accuracy from 56% to 64% (greedy) and
    32% to 40%–45% (sampled). Plain DPO collapses (56% → 20% greedy), a pitfall the chapter shows;
    a fine-tuning term on the chosen answers prevents it, but DPO then gains little.
- Library modules: `omni/train/` (`chat_template`, `sft`, `lora`, `rewards`, `rollout`, `dpo`,
  `grpo`), task modules `omni/eval/tasks/ifeval_mini.py` and `gsm8k_mini.py` (each usable as
  training data with `data.path = "task:<name>"` and as an eval), and stages `sft`, `lora`, `dpo`
  and `grpo`. DPO and GRPO save the trained policy alone in `checkpoints/policy`; LoRA saves the
  merged model in `checkpoints/merged`.
- `omni chat` wraps prompts in the chat template for fine-tuned checkpoints (stages `sft`, `lora`,
  `dpo`, `grpo`) and stops at `<|im_end|>`.
- Config sections `[lora]`, `[dpo]` and `[grpo]`.
- 200 synthetic instruction conversations in `data/samples/text/sft_sample.jsonl`
  (`tools/make_samples.py sft`), and dataset cards for them, SmolTalk (Apache-2.0) and GSM8K (MIT).

- **Part IV chapters 16–18 (release R5):** 16 (discrete tokenizers: VQ, FSQ, RVQ and a speech
  codec from scratch), 17 (a Thinker–Talker that streams speech) and 18 (half-duplex turn-taking
  with barge-in, and a full-duplex model). Each has tests, exercises, solutions, configs, expected
  outputs and bonus notes, and every smoke run learns on a laptop:
  - an image tokenizer reconstructs scenes from 256 codes;
  - the Talker speaks 95% of unseen answers frame-exact, with first audio after a few milliseconds;
  - the duplex model answers 95% of unseen turns correctly and stops a median 240 ms after a
    cut-in.
- Library modules:
  - `omni/tokenizers/` (`vq`, `fsq`, `rvq`, `codec_scratch`, `reused_mimi`);
  - `omni/audio/` (`losses`, `delay_pattern`, `talker`, `streaming`, `latency`, `vad`,
    `turn_taking`, `duplex`);
  - `omni/data/multimodal/` (`synth_speech`, `synth_duplex`);
  - stages `vq`, `codec`, `talker` and `duplex`.
- `omni chat --speak` for Thinker–Talker checkpoints: speaks each answer to a WAV file (and the
  speakers when `sounddevice` is installed) and prints `first_audio_ms`.
- Bundled samples (all synthetic, built-in voice, CC0), with dataset cards:
  - 20 spoken instruction pairs;
  - 5 two-track dialogues.
- A `[codec]` config section, and `talker.n_heads` and `talker.cond_len`.
- A `reused` dependency group: the reused Mimi codec loads through `transformers`, the only place
  where the library uses it (Mimi license CC-BY-4.0, pinned revision).

- **Part III chapters 13–15 (release R4):** 13 (vision: images as tokens), 14 (audio: hearing
  speech) and 15 (video: time and sync), each with tests, exercises, solutions, configs, expected
  outputs and bonus notes. Every smoke run shows real learning on a laptop:
  - 77% held-out question accuracy for a vision-language model trained from scratch;
  - 1.1% word error rate for speech recognition on unseen tone speech;
  - 0% word error rate for a speech-in language model on unseen spoken commands.
- Library modules generated from these chapters:
  - `omni/vision/` (patches, Vision Transformer, pixel shuffle, projector, a plain-PyTorch SigLIP2
    tower, the generic `MultimodalLM`);
  - `omni/audio/` (STFT and log-mel from scratch, equal to Whisper's filterbank; audio encoder;
    CTC; word error rate; a plain-PyTorch Whisper encoder; the speech-in model);
  - `omni/video/` (decoding, frame sampling, interleaving, the audio-visual model);
  - `omni/nn/modern/mrope.py` (time-aligned rotary positions);
  - `omni/data/multimodal/` (image, audio and video data);
  - stages `align`, `vlm-sft`, `asr`, `speech-in-sft` and `av-sft`.
- `omni chat --image PATH` and `--audio PATH` for vision-language and speech-in checkpoints. Chat
  also loads Chapter 06's models now.
- Bundled samples, each with a dataset card:
  - 50 synthetic shape images;
  - 30 LibriSpeech clips;
  - 5 synthetic audio-video clips;
  - `tools/make_samples.py` recreates them.
- Dataset cards for the full runs: LibriSpeech, LibriTTS-R, Visual Genome (`captions-open`),
  FineVision and AVQA (the last two marked non-commercial until verified).
- `artifacts/manifest.toml`, listing the boundary artifacts as pending. `omni fetch` explains a
  pending artifact instead of returning an empty folder.
- Chapter 06's model accepts `embeds` and `rope` inputs, so media and time-aligned positions plug in
  without changing it.
- Config fields: `vision.image_size`, `patch_size`, `width`, `layers`, `heads`; `audio.sample_rate`,
  `window_seconds`, `n_mels`, `width`, `layers`, `heads`.
- The licenses of the reused vision and audio encoders (both Apache-2.0) were verified and pinned to
  revisions in `omni/components.toml`.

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
