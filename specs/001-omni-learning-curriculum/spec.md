# Feature Specification: Omni-from-Scratch Learning Curriculum

**Feature Branch**: `main` (no branch hook configured; spec directory `001-omni-learning-curriculum`)

**Created**: 2026-12-24

**Status**: Draft

**Input**: User description: "Omni-from-Scratch: a comprehensive, highly practical, beginner-friendly learning curriculum and companion codebase that takes a new learner from zero to pro at building a highly efficient omni (any-to-any: text, image, audio/speech, video) model from scratch. Structured like rasbt/LLMs-from-scratch (numbered chapters, each with main code + notebook + summary script + exercises + solutions + tests + bonus folders), FareedKhan-dev/train-llm-from-scratch (one plain-PyTorch path from raw data to aligned model, per-stage JSON configs with smoke configs, docs per stage with diagrams, laptop/CPU track), karpathy/nanochat (single speedrun script, minimal hackable modules, tasks/evals, leaderboard/log), and jingyaogong/minimind + MiniMind-O (tiny reproducible models trainable on one GPU, trainer per stage). Covers: foundations, tokenization (BPE, image patch/VQ tokenizers, audio codecs), transformer from scratch then modernized (RoPE, RMSNorm, SwiGLU, GQA/MLA, MoE, KV cache), text pretraining, data pipelines, efficiency (mixed precision, FlashAttention, compilation, FSDP/parallelism, Muon, profiling, scaling laws), vision-language, speech in/out and streaming/full-duplex (Thinker–Talker, Moshi-style), unified omni model, image generation heads, post-training (SFT, LoRA, DPO, GRPO) across modalities, evaluation, inference/serving and quantization. Every chapter is easy to understand, runnable at small scale on a laptop/single GPU with clear scale-up paths, and teaches good practices, design patterns and efficient approaches. Draws on curated OSS resources in docs/resources.md."

---

## Overview *(context)*

**What it is:** a free, open curriculum plus companion code. A learner who knows basic Python starts here and ends able to design, train, evaluate, and ship a small but real **omni model**: one model that takes text, images, audio/speech, and video as input and answers in text and streaming speech, with optional image generation.

**Why it matters:** the best open material is split up. Some is text-only (LLMs-from-scratch, nanochat). Some is vision-only (nanoVLM). Some is speech-only (Moshi, Mini-Omni). Some is huge production code (Qwen-Omni, Megatron). Nothing walks one learner along **one continuous, runnable path** from zero to an efficient omni model. This curriculum fills that gap.

**Design inspirations** (what we copy from each):

| Source | Pattern adopted |
|---|---|
| rasbt/LLMs-from-scratch | Numbered chapters; each has main notebook, summary script, exercises, solutions, tests, and numbered bonus folders; earlier chapters' code is reused by later ones; a troubleshooting guide and a setup guide. |
| FareedKhan-dev/train-llm-from-scratch | One plain, hand-written path from raw data to an aligned model; every stage has a full config and a tiny "smoke" config; one doc page per stage with a consistent color-coded diagram; a laptop/CPU track; "who this is for" by reader type. |
| karpathy/nanochat | A single "speedrun" command reproduces the whole pipeline; minimal, hackable modules; evaluation tasks as first-class code; a public leaderboard and a dev log of experiments. |
| jingyaogong/minimind, MiniMind-O | Tiny models trainable on one GPU; one trainer per training stage; released small datasets; a 0.1B-scale omni model as proof that omni is learnable at small scale. |
| huggingface/nanoVLM, Ultra-Scale and Smol playbooks | Minimal vision-language model; efficiency and scaling explained with measurements, not only theory. |

---

## Clarifications

### Session 2026-12-24

- Q: What should the capstone omni model take as input and produce as output? → A: Input text, image, audio, video. Output text and streaming speech. Image generation taught in chapter 19 as an optional capstone add-on; no video generation.
- Q: What hardware and budget should the capstone omni speedrun be designed around? → A: Two tiers, same code and recipe. Baseline: one 24 GB GPU, ≤ 24 h or ≤ US$50, model ~0.1–0.3B. Pro: one 8×H100 node, ≤ 8 h or ≤ US$300, model ~0.5–1B.
- Q: Which parts of the default capstone speedrun must be trained from scratch, and which may start from small open pretrained components? → A: Hybrid default. From scratch: text tokenizer, language backbone, modality connectors, speech generator (Talker). Reused by default: small open vision encoder, audio encoder, speech codec. Each reused part is taught from scratch in its own chapter and selectable via an "all-from-scratch" config.
- Q: Which human languages should the capstone model understand and speak (text and speech)? → A: English in the default capstone, plus a bonus "add your own language" recipe (tokenizer extension, data sourcing, speech data, evaluation) with one fully worked second-language example.
- Q: What should be the main way a learner reads and runs each chapter? → A: Single source, many views. Each chapter is one commented, runnable source that is auto-rendered into a notebook, a docs-website page, and the summary script; CI checks that they match.

---

## User Scenarios & Testing *(mandatory)*

### Primary personas

- **Beginner:** knows Python, little or no deep learning. Wants to understand everything from the ground up.
- **Practitioner:** an ML engineer who knows PyTorch-level basics. Wants the omni-specific parts and efficient practices fast.
- **Researcher / builder:** wants a clean, hackable baseline to run ablations and scale up toward a real omni model.
- **Contributor:** wants to add or improve a chapter without breaking consistency.

### User Story 1: From zero to a working text language model (Priority: P1)

A beginner clones the project and follows the setup guide. They then work through the foundations and text chapters: tensors and autograd, tokenization, attention, and a GPT-style model. They pretrain a tiny model on a laptop or free cloud GPU and chat with it, understanding every line along the way.

**Why this priority**: every later modality is built on this language-model backbone. On its own it is already a complete, valuable course (the MVP).

**Independent Test**: a person with only Python knowledge finishes the first text chapters, runs the smoke and full runs, and gets a model that produces readable text. No later chapter is needed.

**Acceptance Scenarios**:

1. **Given** a fresh laptop with no GPU, **When** the learner follows the setup guide and runs the first chapter's smoke run, **Then** it finishes in under 10 minutes and prints the documented expected output.
2. **Given** the learner has finished the tokenizer chapter, **When** they run its tests, **Then** their own tokenizer round-trips text exactly (encode then decode returns the input).
3. **Given** the pretraining chapter, **When** the learner runs the full config on one consumer GPU, **Then** validation loss falls below the documented target and sample generations are shown next to the expected examples.
4. **Given** any chapter, **When** the learner gets stuck on an exercise, **Then** a worked solution and a troubleshooting entry are available.

---

### User Story 2: Build a modern, efficient language-model backbone (Priority: P1)

The learner upgrades the classic model to a modern one: rotary positions, RMSNorm, SwiGLU, grouped-query and latent attention, mixture-of-experts, and a KV cache. They learn the efficiency toolkit (mixed precision, fused attention, compilation, gradient checkpointing, modern optimizers, profiling) and see each technique's speed and memory gain measured. They learn data pipelines and scaling laws, and how to run small experiments that predict large ones.

**Why this priority**: "highly efficient" is a core goal. A slow, naive backbone makes every multimodal chapter too expensive to learn on modest hardware.

**Independent Test**: the learner runs the efficiency benchmark chapter and produces a before/after table (throughput, memory, utilization) for each technique, matching the documented ranges.

**Acceptance Scenarios**:

1. **Given** the classic model from Story 1, **When** the learner applies each modernization step, **Then** each step comes with a test proving it matches a reference implementation numerically, and a measured effect on quality or speed.
2. **Given** the efficiency chapter, **When** the learner enables the documented techniques on one GPU, **Then** training throughput improves by at least the documented factor over the naive baseline at the same quality.
3. **Given** the scaling-laws chapter, **When** the learner trains the provided series of tiny models, **Then** they fit a scaling curve and predict the loss of a larger run within the documented tolerance.
4. **Given** the data chapter, **When** the learner runs the filtering, deduplication, and mixing pipeline on a sample corpus, **Then** they get a cleaned, tokenized dataset and a report of what was removed and why.

---

### User Story 3: Teach the model to see and hear (Priority: P2)

The learner adds perception: images (patches, pretrained or from-scratch vision encoders, projectors, resolution handling), audio (waveforms, spectrograms, audio encoders, speech recognition), and video (frame sampling, time-aligned positions, audio-video sync). Each gets a small runnable model: a tiny vision-language model, a speech-in model, and a video question-answering demo.

**Why this priority**: perception is the first step from LLM to omni, and the most common real-world need.

**Independent Test**: starting from a provided backbone checkpoint (no need to have done Story 2), the learner trains the tiny vision-language model and answers questions about images at the documented accuracy.

**Acceptance Scenarios**:

1. **Given** a provided backbone checkpoint, **When** the learner runs the vision chapter's full config on one GPU, **Then** the model answers image questions on the chapter's eval set at or above the documented score.
2. **Given** the audio chapter, **When** the learner feeds a short spoken question, **Then** the model returns a correct text answer and a transcript, with word error rate within the documented range.
3. **Given** the video chapter, **When** a short clip with speech is provided, **Then** the model answers questions that need both visual and audio information.

---

### User Story 4: Make the model speak, in real time (Priority: P2)

The learner turns audio into discrete tokens (speech codecs, multi-codebook quantization, frame-rate trade-offs) and builds speech output. They cover streaming text-to-speech, the Thinker–Talker pattern (one part reasons, a second part speaks), and Moshi-style full-duplex conversation where the model can listen and talk at the same time and handle interruptions.

**Why this priority**: natural voice interaction is what makes a model "omni" rather than just multimodal. It is also the least documented area in open education.

**Independent Test**: the learner runs the speech-output chapter's demo. Spoken input produces a spoken answer, and the time to first audio is measured and shown.

**Acceptance Scenarios**:

1. **Given** the codec chapter, **When** the learner encodes and decodes speech with their trained or provided codec, **Then** the reconstruction quality and bitrate are reported and fall within documented ranges.
2. **Given** the Thinker–Talker chapter, **When** the user speaks a question, **Then** the model streams a spoken answer, with first audio under the documented latency on one GPU.
3. **Given** the full-duplex chapter, **When** the user interrupts mid-answer, **Then** the model stops or adapts within the documented response time. A simpler half-duplex (voice-activity-based) baseline is also provided for comparison.

---

### User Story 5: Capstone — train a tiny omni model end to end with one command (Priority: P2)

The learner runs a single "omni speedrun" command. It reproduces the full pipeline: tokenizers, backbone pretraining, modality alignment, joint omni training, instruction tuning, evaluation, and a demo app. The result is a small omni model that takes text, image, audio, and video and answers in text and streaming speech. A report card of results is produced and can be submitted to a public leaderboard.

**Why this priority**: it ties every chapter into one reproducible artifact, the "proof" that the learner can build an omni model from scratch.

**Independent Test**: on the documented reference hardware, the speedrun completes within the documented time and cost and produces a report card and a working demo.

**Acceptance Scenarios**:

1. **Given** the baseline-tier machine (one 24 GB GPU), **When** the learner runs the speedrun with the baseline config, **Then** it completes within 24 hours and produces checkpoints, a report card, and a demo.
2. **Given** the pro-tier machine (one 8×H100 node), **When** the learner runs the same speedrun with the pro config, **Then** it completes within 8 hours and the report card shows higher scores than the baseline tier on every modality.
3. **Given** the smoke version of the speedrun, **When** run on a laptop CPU, **Then** it completes end to end in under 30 minutes, proving the pipeline works (quality is not expected).
4. **Given** a finished speedrun, **When** the learner submits the report card, **Then** it can be compared on the leaderboard by score, time, cost, and hardware.
5. **Given** the capstone architecture chapter, **When** the learner reads it, **Then** they can explain and choose between the main omni designs: adapter-based vs. native early fusion, separate Talker vs. multi-stream vs. interleaved speech tokens, and discrete vs. diffusion image output.

---

### User Story 6: Post-train and align across modalities (Priority: P3)

The learner turns base models into assistants: instruction tuning with chat templates, parameter-efficient tuning (LoRA and variants), preference optimization (DPO and relatives), and reinforcement learning with verifiable rewards (GRPO and relatives). They cover text first, then multimodal and spoken data, with basic safety behavior.

**Why this priority**: high value, but it depends on having a base model. Text post-training can also be learned right after Story 1, starting from the downloadable modern base checkpoint (Story 2 does not need to be completed).

**Independent Test**: after Story 1, starting from the downloadable modern base checkpoint, the learner runs the text post-training chapters and shows a measurable gain on the chapter's instruction-following and reasoning evals.

**Acceptance Scenarios**:

1. **Given** a base model, **When** the learner runs supervised instruction tuning, **Then** it follows the chat format and the chapter eval shows the documented improvement.
2. **Given** a tuned model, **When** the learner runs reinforcement learning with verifiable rewards on math-style tasks, **Then** accuracy improves over the starting point by the documented margin.
3. **Given** the omni post-training chapter, **When** multimodal and spoken instruction data are used, **Then** the omni model's eval scores improve without a regression beyond the documented tolerance on text-only evals.

---

### User Story 7: Evaluate, optimize, and ship (Priority: P3)

The learner measures the model honestly (text, vision, speech, and omni benchmarks; latency; contamination checks; human-style spot checks). They then make it fast and small for real use: batching, streaming pipelines, speculative decoding, 8-bit and 4-bit quantization, serving behind an API, and running on a laptop.

**Why this priority**: it turns a research artifact into something usable and teaches the evaluation discipline pros rely on.

**Independent Test**: the learner runs the evaluation harness on any provided checkpoint and gets a full report. They then quantize and serve it, with measured speed and quality changes.

**Acceptance Scenarios**:

1. **Given** any checkpoint, **When** the evaluation command runs, **Then** a single report shows scores per modality, latency, and memory, with comparisons to the reference model.
2. **Given** the quantization chapter, **When** the learner quantizes the omni model, **Then** memory drops by the documented factor and quality loss stays within the documented tolerance.
3. **Given** the serving chapter, **When** the model is served locally, **Then** a client can hold a voice and image conversation through the documented interface.

---

### User Story 8: Scale up and take the practitioner shortcut (Priority: P3)

A practitioner or researcher learns how to go beyond one GPU. Topics: data, tensor, pipeline, context, and expert parallelism; sharded training; communication overlap; and cost planning. They also learn the "shortcut" path: fine-tuning existing open omni models instead of training from scratch, and how to decide which path to take.

**Why this priority**: needed to reach "pro" level, but most learners can complete the core without multiple GPUs.

**Independent Test**: on a multi-GPU machine, the learner runs the distributed chapter and shows near-linear scaling within the documented efficiency. Without GPUs, the simulated/explained walkthrough and cost calculator still work.

**Acceptance Scenarios**:

1. **Given** a machine with 2 or more GPUs, **When** the learner switches the capstone config to a distributed setup, **Then** throughput scales by at least the documented efficiency.
2. **Given** a compute budget, **When** the learner uses the planning guide, **Then** they get a recommended model size, data size, and expected time and cost.
3. **Given** the practitioner appendix, **When** the learner fine-tunes a provided open omni model on a small custom task, **Then** they finish within the documented time on one GPU.

---

### User Story 9: Contribute a chapter consistently (Priority: P3)

A contributor adds a new bonus topic or chapter. A chapter template, contribution guide, and automated checks make sure it follows the same structure, style, tests, and diagram conventions as the rest.

**Why this priority**: keeps the curriculum coherent and current as the field moves fast.

**Independent Test**: a contributor copies the chapter template, fills it in, and the automated checks pass or fail with clear messages about what is missing.

**Acceptance Scenarios**:

1. **Given** the chapter template, **When** a contributor creates a new chapter missing exercises or a smoke config, **Then** the automated check fails and names the missing parts.
2. **Given** a complete new chapter, **When** checks run, **Then** its smoke run and tests pass on all supported operating systems.

---

### Edge Cases

- **No GPU at all:** every chapter has a laptop/CPU smoke track and points to free cloud notebooks for full runs.
- **Apple Silicon or other non-NVIDIA hardware:** chapters run with documented fallbacks (e.g., no fused kernels). Known numeric differences are listed.
- **Out of memory:** each chapter documents the memory needed per config and an ordered list of memory-saving switches (smaller batch, accumulation, checkpointing, lower precision, smaller model).
- **Learner skips chapters:** downloadable checkpoints and processed data are provided at every chapter boundary, so any chapter can start without the earlier ones.
- **Dataset unavailable, gated, or license-restricted:** each dataset has a documented alternative and a tiny bundled sample for smoke runs. Licenses are stated in dataset cards.
- **Slow or limited internet:** smoke runs use only small bundled or one-shard data. Full-run download sizes are stated up front.
- **Training diverges (loss spikes, NaNs):** a diagnosis checklist (learning rate, precision, normalization, data issues) and a known-good reference log are provided to compare against.
- **Results vary between runs:** documented seeds and expected ranges (not single numbers) are given, with known sources of nondeterminism explained.
- **Upstream tools change:** the environment is pinned and checked regularly. Breaking changes are tracked in a changelog.
- **Third-party pretrained parts (e.g., an off-the-shelf audio or vision encoder):** always paired with a from-scratch option so "from scratch" holds, with license notes for the borrowed ones.
- **Non-English learners and non-English data:** the default capstone is English-only. Learners who need another language follow the "add your own language" recipe (FR-043). The tokenizer chapter explains how vocabulary choices affect non-English text efficiency. Content is written in plain English that translates well.
- **Misuse of speech generation (voice cloning):** speech chapters include responsible-use notes and do not ship voice-cloning-of-real-people demos.

---

## Requirements *(mandatory)*

### Functional Requirements

**A. Curriculum structure**

- **FR-001**: The curriculum MUST be organized as numbered parts and chapters that build on each other, in the order of the Chapter Map below. A top-level table of contents lists each chapter with its main notebook, summary script, and supplementary folder.
- **FR-002**: The curriculum MUST offer at least three learning tracks: **Laptop track** (CPU, smoke runs only), **Single-GPU track** (full runs on one 24 GB GPU; capstone baseline tier), and **Scale-up track** (multi-GPU up to one 8×H100 node; capstone pro tier). It MUST also offer a **Practitioner fast path** that marks which chapters to skim or skip.
- **FR-003**: The curriculum MUST state the prerequisites, estimated reading time, estimated compute time and cost, and learning objectives at the top of every chapter.
- **FR-004**: The curriculum MUST provide downloadable checkpoints and processed data at every chapter boundary so any chapter can be started on its own.
- **FR-005**: The curriculum MUST include a "How to use this curriculum" guide that explains the tracks and the chapter structure, and how to get help, for each persona.

**B. Standard chapter anatomy (every chapter)**

- **FR-006**: Every chapter MUST contain:
  - a plain-language overview with at least one diagram, following the shared color code for data, steps, model, loss, checkpoint, and output;
  - one commented, runnable chapter source (the single source of truth), from which these are generated automatically: the main step-by-step notebook, the docs-website page, and the standalone summary script with the chapter's final code;
  - a smoke config, plus a full config for every chapter that trains a model;
  - exercises with worked solutions;
  - automated tests;
  - an "Expected output" block for every runnable step;
  - a "Good practices and common pitfalls" box;
  - a "Scale-up path" box (what changes at 10× and 100× size);
  - a "Further reading" list linking to curated open-source resources.
- **FR-007**: Every chapter MUST explain each concept in this order: intuition (plain words and a picture) → minimal code from scratch → test against a reference → efficient or production version → measured comparison.
- **FR-008**: Chapters MAY contain numbered bonus folders for optional deeper topics (e.g., alternative architectures, extra datasets, loading open-weight models). These MUST be clearly marked optional.
- **FR-009**: Code finished in one chapter MUST be promoted into a shared, growing library that later chapters import. Learners never copy-paste earlier code, and each chapter's additions stay small and easy to read.

**C. Runnability, reproducibility, efficiency**

- **FR-010**: Every chapter's smoke run MUST complete on a typical laptop CPU in under 10 minutes. Every training chapter's full run MUST state its reference hardware, time, and memory.
- **FR-011**: Every full run MUST be reproducible from a fixed seed and a pinned environment. Results MUST be reported as expected ranges, along with a reference training log to compare against.
- **FR-012**: Every training stage MUST be driven by a small, readable config file. Any field can be overridden from the command line, and every stage has a matching smoke config.
- **FR-013**: The curriculum MUST provide a single end-to-end "omni speedrun" command (with a smoke variant) that reproduces the capstone, and a dev log describing the experiments behind the reference settings. The capstone model MUST accept text, image, audio, and video as input and MUST produce text and streaming speech as output. Image output MUST be available as an optional add-on stage (from chapter 19) that the default speedrun does not need. Video output is excluded.
- **FR-014**: The curriculum MUST provide a public leaderboard format: a report card with scores, wall-clock time, cost, and hardware, so learners can compare speedrun results.
- **FR-015**: Every efficiency technique taught MUST come with a benchmark that measures its effect on speed, memory, and quality against the naive baseline on the learner's own hardware.

**D. Content coverage** (see Chapter Map for order)

- **FR-016**: Foundations MUST cover tensors, automatic differentiation built from scratch, the training loop, debugging habits, and the needed math in plain language.
- **FR-017**: Tokenization MUST cover byte-pair encoding built from scratch, image tokenization (continuous patches and discrete quantized tokens), and audio tokenization (spectrogram features and speech codec tokens), with the trade-offs of each.
- **FR-018**: The language backbone MUST be built first in classic form (attention, multi-head attention, transformer block, GPT), then modernized step by step: rotary positions, RMSNorm, SwiGLU, grouped-query attention, latent attention, mixture-of-experts, KV cache, and stability tricks such as QK normalization.
- **FR-019**: Pretraining MUST cover the training loop at scale, learning-rate schedules, checkpointing and resuming, sampling strategies, and loss-based evaluation.
- **FR-020**: Data MUST cover sourcing, licensing, quality filtering, deduplication, decontamination, mixing ratios, sequence packing, and multimodal data pairing (image-text, audio-text, video-audio-text, interleaved).
- **FR-021**: Efficiency MUST cover mixed and low precision, fused/memory-efficient attention, compilation, gradient checkpointing and accumulation, modern optimizers (including Muon), profiling, and hardware utilization metrics.
- **FR-022**: Scaling MUST cover scaling laws, compute budgeting, small-scale ablation design, and hyperparameter transfer from small to large models.
- **FR-023**: Distributed training MUST cover data parallel, sharded data parallel, and tensor, pipeline, context, and expert parallelism concepts, plus communication overlap. A runnable multi-GPU example is required, along with an explained walkthrough for learners without multiple GPUs.
- **FR-024**: Vision MUST cover image encoders (from scratch and pretrained), projectors, resolution and tiling, visual token compression, and a tiny vision-language model.
- **FR-025**: Audio understanding MUST cover waveforms, spectrograms, audio encoders, speech recognition, and a speech-in language model.
- **FR-026**: Video MUST cover frame sampling, time-aligned positional encoding across audio and video, and audio-visual question answering.
- **FR-027**: Speech output MUST cover speech codecs, multi-codebook prediction, streaming synthesis, the Thinker–Talker pattern, latency measurement, a half-duplex baseline, and Moshi-style full-duplex conversation with interruption handling.
- **FR-028**: Image generation MUST cover at least two approaches inside a language model: autoregressive over discrete image tokens, and a diffusion or flow-matching head (Transfusion/BAGEL style), with their trade-offs.
- **FR-029**: The omni chapter MUST cover the main fusion designs (adapter-based vs. native early fusion), modality-specific vs. shared parameters (e.g., mixture-of-transformers), staged training curricula (alignment → joint pretraining → instruction tuning), and cross-modal data balancing. It MUST include a decision guide for choosing a design under a given compute budget.
- **FR-030**: Post-training MUST cover chat templates, supervised instruction tuning, parameter-efficient tuning, preference optimization, and reinforcement learning with verifiable rewards. It covers text first, then multimodal and spoken data, plus basic safety behavior.
- **FR-031**: Evaluation MUST cover text, vision, speech, and omni benchmarks; latency and memory metrics; contamination checks; and how to read results honestly. It provides one evaluation command that produces a single report.
- **FR-032**: Inference and deployment MUST cover KV caching, batching, streaming pipelines, speculative decoding, 8-bit and 4-bit quantization, local serving behind an interface, and an interactive demo (voice and image chat).
- **FR-033**: A practitioner appendix MUST cover fine-tuning existing open omni models and how to choose between building from scratch and fine-tuning.

**E. Good practices and patterns (cross-cutting)**

- **FR-034**: The curriculum MUST include a "Patterns and Practices" handbook collecting, with examples from the code:
  - start tiny and overfit one batch;
  - test each component against a reference;
  - change one thing at a time;
  - log everything;
  - compare to known-good curves;
  - budget compute before training;
  - prefer simple readable code first, then optimize measured bottlenecks;
  - keep configs small and explicit;
  - version data and checkpoints.
- **FR-035**: The pitfalls box required by FR-006 MUST use "symptom → cause → fix" rows and list at least 3 common mistakes for the chapter.
- **FR-036**: The curriculum MUST provide a glossary, a troubleshooting guide, a hardware and cloud cost guide, and a curated references appendix linked to `docs/resources.md`.

**E2. Readability (easy to understand, checked automatically)**

- **FR-044**: Every chapter MUST open with an **"In one sentence"** summary (≤ 30 words) and an **everyday analogy** (≤ 3 sentences), before any technical detail. It MUST close with a **"Recap"** of exactly 5 bullets, each one sentence.
- **FR-045**: Learner-facing prose MUST meet these limits, verified by the chapter checker. Scope: every chapter and appendix source (`main.py`), exercise and solution files, README-only appendices, and `docs/*.md` pages. Tests and maintainer tooling are excluded. Within prose, code, tables, math blocks, and quoted output are excluded. The code-cell rules below apply to percent-format files only.
  - Average sentence length ≤ 20 words; no sentence longer than 35 words.
  - Every code cell is directly preceded by a prose cell that says, in plain words, what the code does and why.
  - Every abbreviation is spelled out on first use in that chapter (e.g., "multi-head attention (MHA)").
  - Every code cell is ≤ 40 lines, and every function has a one-line docstring.
- **FR-046**: Every new idea MUST be shown on a tiny concrete example the learner can check by hand (e.g., 3 tokens, 2 dimensions) before the general version. Hand-checkable numbers MUST appear in the Expected output.
- **FR-047**: The curriculum MUST include a one-page **learner roadmap** (`docs/roadmap.md`): a visual "zero → pro" map in plain words showing every part and chapter, what each one gives the learner, the study time, and the hardware needed.
- **FR-048**: Chapter 03 (Attention from scratch) MUST be produced first as the **pilot chapter**. Its tone, depth, and structure are the reference every other chapter follows, and the chapter template MUST be derived from it.
- **FR-049**: Every value an acceptance scenario calls "documented" (target, range, score, factor, tolerance, latency, margin, time, efficiency) MUST be recorded, with its measured source run, in `docs/targets.md` and in the owning chapter's `expected/` folder before that chapter is marked verified.

**F. Quality and maintenance**

- **FR-037**: All chapter tests and smoke runs MUST run automatically on every change, on the three major desktop operating systems. The same automation MUST regenerate each chapter's notebook, docs page, and summary script from the chapter source, and MUST fail if any committed generated file differs from what is regenerated. Learners never edit generated views as the source.
- **FR-038**: A chapter template and contribution guide MUST exist. An automated check MUST verify every chapter has all required parts (FR-006) and report which are missing.
- **FR-039**: A changelog MUST record content and environment changes. Each chapter MUST show its last-verified date.
- **FR-040**: Speech-generation chapters MUST include responsible-use guidance and MUST NOT ship demos that clone real people's voices.
- **FR-041**: All bundled data, provided checkpoints, and third-party components MUST state their licenses. (From-scratch alternatives for reused components: see FR-042.)
- **FR-042**: The default capstone speedrun MUST train these from scratch: the text tokenizer, the language backbone, the modality connectors (projectors/adapters), and the speech generator (Talker). It MAY reuse small, openly licensed pretrained components for the vision encoder, the audio encoder, and the speech codec only. An "all-from-scratch" capstone config MUST exist that replaces every reused component with the learner's own from chapters 13, 14, and 16. Its expected time, cost, and quality difference MUST be documented.
- **FR-043**: The default capstone MUST target English for text and speech input and output. The curriculum MUST include a bonus "add your own language" recipe that covers tokenizer extension, text and speech data sourcing, speech-generator adaptation, and per-language evaluation. It MUST include one fully worked second-language example, with its own smoke and full configs and report card.

### Curriculum Scope: Chapter Map

| Part | # | Chapter | Learner can… (outcome) |
|---|---|---|---|
| **0. Start** | 00 | Setup and how to use this curriculum | Pick a track, set up any machine, run a smoke test |
| | 01 | Tensors, autograd and the training loop from scratch | Build a tiny autodiff engine and train a small network; debug training |
| **I. Language backbone** | 02 | Text data and tokenization | Build and train a BPE tokenizer; measure compression |
| | 03 | Attention from scratch | Implement causal multi-head attention and verify against a reference |
| | 04 | A GPT model from scratch | Assemble a full GPT and count parameters and FLOPs |
| | 05 | Pretraining a tiny language model | Train, checkpoint, resume, sample, evaluate |
| | 06 | Modern architecture | Add RoPE, RMSNorm, SwiGLU, GQA, MLA, MoE, KV cache; measure each |
| | 07 | Data at scale | Filter, deduplicate, decontaminate, mix, and pack a corpus |
| | 08 | Efficiency on one GPU | Apply precision, fused attention, compilation, checkpointing, Muon; profile and raise utilization |
| | 09 | Scaling laws and experiment design | Fit scaling curves, budget compute, run ablations |
| | 10 | Multi-GPU and distributed training | Explain and run data, sharded, tensor, pipeline, context, and expert parallelism |
| **II. Making it an assistant** | 11 | Instruction tuning and LoRA | Build chat templates; full and parameter-efficient tuning |
| | 12 | Preferences and reinforcement learning | Train reward models; DPO; GRPO with verifiable rewards; reasoning |
| **III. Perception** | 13 | Vision: images as tokens | Build a tiny vision-language model |
| | 14 | Audio: hearing speech | Build a speech-in model; measure word error rate |
| | 15 | Video: time and sync | Answer questions needing both frames and sound |
| **IV. Generation beyond text** | 16 | Discrete tokenizers for images and audio | Train a VQ image tokenizer and a speech codec; reason about frame rates and bitrates |
| | 17 | Speaking: streaming speech output | Build a Thinker–Talker; measure time to first audio |
| | 18 | Full-duplex conversation | Build listen-while-speaking with interruptions; compare to a half-duplex baseline |
| | 19 | Generating images inside the model | Compare autoregressive image tokens vs. a diffusion/flow head |
| **V. Omni** | 20 | Unified omni architecture and training curriculum | Choose a fusion design; stage the training; balance modalities |
| | 21 | Omni post-training and safety | Tune with multimodal and spoken instructions without losing text skills |
| | 22 | Evaluation done right | Produce an honest multi-modality report card |
| | 23 | Inference, quantization and serving | Make it fast and small; serve a voice and image chat demo |
| | 24 | Capstone: the omni speedrun | Reproduce the full omni model with one command; submit to the leaderboard |
| **Appendices** | A–G | A. framework primer · B. math refresher · C. references (→ docs/resources.md) · D. troubleshooting · E. hardware and cloud cost guide · F. glossary · G. practitioner path: fine-tuning open omni models | — |

### Key Entities

- **Chapter**: a numbered learning unit built from one chapter source. Its notebook, docs page, and summary script are generated views of that source. Has an overview, objectives, prerequisites, time/compute estimate, notebook, summary script, configs, exercises, solutions, tests, expected outputs, pitfalls, scale-up notes, further reading, optional bonus folders, and a last-verified date.
- **Learning Track**: a path through chapters (Laptop, Single-GPU, Scale-up, Practitioner fast path). Each chapter is marked required, optional, or skip for each track.
- **Stage Config**: the readable settings for one training stage, in a smoke and a full variant, overridable from the command line.
- **Shared Library Module**: reusable code promoted from a finished chapter and imported by later chapters.
- **Checkpoint / Boundary Artifact**: a downloadable model or processed dataset at a chapter boundary, with its license and the settings that produced it.
- **Dataset Card**: describes a dataset's source, size, license, modality, alternatives, and bundled sample.
- **Speedrun Report Card**: the result of a capstone run: scores per modality, latency, time, cost, hardware, config, and seed. This is the unit of leaderboard comparison.
- **Exercise / Solution**: a graded learning task with a worked answer and, where possible, an automatic check.
- **Reference Resource**: a curated external open-source project, paper, or dataset linked from chapters (source: `docs/resources.md`).

---

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A learner with only basic Python finishes Part 0 and Part I through chapter 05 and has a text model producing readable sentences within **2 weekends (≈ 16 study hours)** on the Laptop or free-cloud track. (The chapters' own estimates add up to about 21 hours; the pilot study measures which is right.)
- **SC-002**: **100%** of chapters include every required part (FR-006), checked automatically.
- **SC-003**: **100%** of chapter smoke runs finish in **under 10 minutes** on a typical laptop CPU. The full speedrun smoke variant finishes in **under 30 minutes**.
- **SC-004**: The capstone omni speedrun meets both tiers with the same code:
  - **Baseline tier:** one 24 GB GPU in **≤ 24 hours**, or **≤ US$50** of rented compute (model ~0.1–0.3B).
  - **Pro tier:** one 8×H100 node in **≤ 8 hours**, or **≤ US$300** (model ~0.5–1B).

  Both yield a model that accepts text, image, audio, and video and answers in text and streaming speech.
- **SC-005**: The capstone demo's time to first spoken audio is **under 1 second** on a single 24 GB GPU, for models from both tiers.
- **SC-006**: Following the efficiency chapter raises single-GPU training throughput by **at least 3×** over the naive baseline from chapter 05, at equal or better validation loss.
- **SC-007**: The scaling-laws exercise predicts a 10×-larger run's final loss within **5%**.
- **SC-008**: In pilot testing (see Assumptions), **at least 90%** of learners rate chapter explanations "clear" or "very clear". **At least 80%** complete each chapter's exercises without opening the solution more than once.
- **SC-009**: **At least 85%** of pilot learners can correctly explain, in their own words, the trade-offs between the main omni designs after chapter 20 (checked with a short quiz).
- **SC-010**: Every chapter can be started on its own using boundary artifacts. **100%** of chapter boundaries have downloadable checkpoints or data.
- **SC-011**: All automated tests pass on the three major desktop operating systems on every change, and every chapter has been re-verified within the last **6 months**.
- **SC-012**: Every concept chapter links to **at least 3** curated open-source references.
- **SC-013**: **100%** of chapters pass the automated readability checks (FR-044–FR-046) on every change. In pilot testing, learners report needing to re-read a paragraph "rarely or never" for **at least 80%** of chapters.

---

## Assumptions

- **Audience baseline:** learners can read and write basic Python. No prior deep-learning knowledge is assumed (Appendix A and chapter 01 cover it).
- **Language and framework:** the user's input points to Python with plain, hand-written deep-learning code ("plain PyTorch"), with minimal high-level training libraries in the core path. High-level libraries appear only in comparison, bonus, or practitioner sections. Final tool choices are confirmed in the planning phase.
- **Reference hardware (confirmed 2026-12-24):** "single GPU" / baseline tier means one consumer or cloud GPU with 24 GB memory. "Pro tier" means one node with 8×H100-class GPUs. "Laptop" means a modern laptop with 16 GB RAM and no discrete GPU. The Scale-up track covers 2–8 GPUs on one node.
- **Capstone scope (confirmed 2026-12-24):** see FR-013. The default speedrun covers text, image, audio, and video in; text and streaming speech out. Image generation is an optional add-on. **Video generation is out of scope.**
- **Scale of "from scratch":** the capstone is small: ~0.1–0.3B parameters (baseline tier) and ~0.5–1B (pro tier), in the spirit of MiniMind-O and nanochat. The curriculum shows how the same recipe scales, but does not train frontier-size models.
- **Pretrained parts (confirmed 2026-12-24):** see FR-042. Only the vision encoder, the audio encoder, and the speech codec may be reused by default. The language backbone is never reused in the core path; starting from an open pretrained LLM belongs to the practitioner appendix (G) only.
- **Data:** only openly licensed public datasets are used. Small samples are bundled for smoke runs; larger data is downloaded on demand.
- **Delivery format (confirmed 2026-12-24):** a public code repository. Each chapter has one runnable source that is rendered into a notebook (runnable locally or in free cloud notebooks), a documentation-website page, and a summary script (FR-006, FR-037). Video lectures are out of scope for v1.
- **Content language:** curriculum text is in English, written in plain, simple sentences.
- **Pilot testing:** at least 10 learners per Part, recruited per release, answering a 4-question feedback form on every chapter: clarity (1–5), exercise completion, time spent, and how often they had to re-read a paragraph. SC-001, SC-008, SC-009, and SC-013 are measured on this group.
- **Model language (confirmed 2026-12-24):** see FR-043. Which language is the worked second-language example is decided during planning, based on open speech and text data availability.
- **Release strategy:** parts are released in order (Part 0–I first as the MVP), each part usable on its own when released.
- **Dependencies:** the curated resource list in `docs/resources.md`, public datasets (e.g., FineWeb-family text, FineVision-style image-text, Emilia-style speech), and open evaluation suites.
