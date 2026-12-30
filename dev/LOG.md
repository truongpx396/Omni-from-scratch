# Experiment log

One entry per experiment, newest first. Every change to a reference config needs an entry.

Use this format:

```markdown
## YYYY-MM-DD: short title

- **Question:** what you wanted to find out.
- **Change:** what you changed (config diff, code commit).
- **Result:** the numbers (loss, throughput, memory, time, cost), with hardware.
- **Decision:** what you will do next, and why.
```

## 2026-12-31: quickstart V1–V11 and the constitution review, release 0.1.0

- **Question:** does every quickstart step work as written, and does every chapter meet the
  constitution's seven principles?
- **Change:** ran the quickstart on an Apple Silicon laptop CPU (PyTorch 2.16.0); reviewed all 27
  chapters and appendices.
- **Result:**
  - Prerequisites: `omni doctor` recommends the laptop track (26 GB RAM).
  - V1: `build_chapters --check` and `check_chapters` pass (27 chapters); 612 tests pass in 17 min.
  - V2: ch01 accuracy 0.996 (2 s); ch02 round trip exact, 3.29 bytes per token (1 s); ch05 loss
    7.64 to 4.81, validation 4.91 (30 s); `omni chat` writes English-like nonsense, as expected.
  - V3: `omni fetch ch06/modern-base` reports it pending (task T083); ch13 runs on its own: loss
    5.97 to 0.20, held-out question accuracy 77% (35 s).
  - V4 and the GPU halves of V8 and V10: not run (they need GPUs; see each `expected/PENDING`).
  - V5: the 10× prediction 3.561 against a measured 3.570, an error of 0.2% (220 s).
  - V6, on smoke checkpoints (the artifacts are pending): speech in transcribes a spoken "up"
    correctly; speech out streams its first audio after 9–14 ms on the CPU.
  - V7: the smoke speedrun ran S0–S6 in 4.1 min (logged 2026-12-26); `omni submit` validates its
    report and writes an entry.
  - V9, on ch06's smoke model: int4 shrinks the checkpoint from 2.32 to 1.44 MB with core-mini
    unchanged at 0.225 (the tiny model's unquantized embeddings limit the saving).
  - V10: 4 simulated ranks train in 4 s; `omni plan --gpu h100-80gb --hours 8` gives 308M
    parameters on 6.16B tokens.
  - V11: the docs site builds with no issues; 152 resource links checked, none broken.
  - Deviations, now fixed in the quickstart: Chapter 10's summary has no `--simulate` flag (it
    always simulates); the planner's hardware id is `h100-80gb`; `torchrun` needs
    `-m omni.cli.main`; the test command also skips `slow` tests. Running Chapter 10's summary
    from the wrong folder made a rank crash, and `simulate` then waited out its full timeout; it
    now stops at once.
  - Constitution review: every chapter passes Principles I–VII. Appendix G lacked a scale-up path
    (added). One recorded exception: 21 chapters still wait for their GPU reference runs (plan.md
    Complexity Tracking).
- **Decision:** release 0.1.0. Next: the GPU reference runs (T192), then the first pilot (T188).

## 2026-12-31: pilot-testing protocol (SC-001, SC-008, SC-009, SC-013)

- **Question:** how will each release measure whether learners find the chapters clear?
- **Change:** a 4-question form, `.github/DISCUSSION_TEMPLATE/chapter-feedback.yml`, linked from
  every chapter's "Feedback" section (task T187). It needs GitHub Discussions turned on, with a
  "Chapter feedback" category.
- **Protocol:**
  1. Per release, recruit at least 10 learners per Part in GitHub Discussions, from at least two
     tracks (laptop and free cloud). Note each learner's starting level (basic Python only, or more).
  2. Learners answer the form after every chapter: clarity (1–5), exercises finished without
     opening the solutions more than once, hours spent, and how often they re-read a paragraph.
  3. After Chapter 20, learners take its 10-question quiz (`chapters/ch20_omni/quiz.md`) without
     the answer key; a maintainer marks it with `solutions/quiz_answers.md`.
  4. For SC-001, learners with only basic Python log study hours for ch00–ch05 and say whether
     their model writes readable sentences.
- **Pass marks, per chapter unless noted:**
  - SC-008: at least 90% answer 4 or 5 for clarity, and at least 80% answer "yes" for exercises.
  - SC-009: at least 85% pass the Chapter 20 quiz (8 of 10 or better).
  - SC-013: learners answer "never" or "rarely" for re-reading in at least 80% of chapters.
  - SC-001: the median learner with only basic Python finishes ch00–ch05 in 16 hours or less.
- **Reporting:** a log entry per release with each chapter's numbers and each criterion's pass
  or fail; an issue for every chapter below a mark (task T188).
- **Decision:** run the first pilot once Discussions is on and the GPU reference runs are
  published, so learners can fetch every boundary artifact.

## 2026-12-31: safety refusals that hold on new phrasings (Chapter 21)

- **Question:** why did Chapter 21's smoke test fail on Windows (safety 57%, then 50%)?
- **Change:** measured four seeds on a laptop, then trained on seven phrasings instead of three;
  the two held-out evaluation phrasings did not change.
- **Result:** with three phrasings, safety scored 63%, 73%, 77% and 87% on a laptop, and 50% on
  Windows: on new phrasings the model refused all or nothing, so it had learned the sentence
  pattern, not the action. More safety data (30% of the mixture) did not help (63% at worst).
  With seven phrasings: 87%, 93%, 93% and 100%; the notebook goes from 50% to 93%, and the smoke
  speedrun's safety from 0.70 to 1.00. The other scores did not change beyond noise.
- **Decision:** keep seven phrasings; the smoke test requires 65% (the untuned model scores 50%).

## 2026-12-26: chapters 19–21 and the smoke speedrun on a laptop CPU

- **Question:** do image generation, the omni Thinker, omni post-training and the one-command
  speedrun work end to end on a laptop?
- **Change:** first runs of chapters 19, 20, 21 and 24 (PyTorch 2.16.0, Apple Silicon laptop).
- **Result:**
  - ch19: the flow head reaches 100% faithfulness in 3,000 steps (a blank image scores 52%); the
    code model reaches 85% with a properly trained VQ tokenizer. Two traps: adding the text loss
    (weight 0.2) dropped faithfulness to about 40%, so its default weight is 0; and with LayerNorm
    and GELU instead of RMSNorm and SwiGLU, the samples ignore the caption (39% against 98%).
  - ch20: 3,000 steps from scratch in 149 s; text 100%, images 77%, word error rate 0.41, clips
    74%. The mixture-of-transformers option equals the shared model at the start.
  - ch21: images 0% → 100%, clips 0% → 100%, spoken 0% → 30%, refusals 50% → 73%; text 100% →
    97%, within the 5-point guard.
  - Smoke speedrun, S0–S6: 4.1 minutes (target 30). Text 85%, safety 70%, VQA 55%, word error rate
    0.38, speech out 90%, audio-video QA 100%. Two bugs found on the way: S2 rebuilt S1's model
    without QK-norm, RMSNorm and SwiGLU, so `shared` now sets them (and a test compares S1–S4);
    and S4's chat tuning made the Thinker forget S3's bare `transcribe:` prompt (word error rate
    1.18), so S4 now trains transcripts in the chat format and S6 asks for them the same way.
  - `omni plan` for the baseline tier: 19.9 h, US$7.95, within its limits.
- **Decision:** ready, except the GPU reference runs (T158, T163, T167, T175–T177) and the Spanish
  run (T180).

## 2026-12-26: chapter 10 and appendices E and G on a laptop CPU

- **Question:** can every parallelism strategy be taught and checked without GPUs?
- **Change:** CPU processes joined by gloo (PyTorch 2.16.0, Apple Silicon laptop).
- **Result:**
  - gloo supports all-reduce, all-gather, reduce-scatter, all-to-all and point-to-point; FSDP2
    works on the CPU with an explicit device mesh (without one, device detection fails on macOS).
  - Data, fully sharded, tensor, pipeline, context and expert parallelism all match one process on
    2 and 4 ranks; FSDP gives the same losses as data parallelism.
  - Two traps found: saving a sharded model must gather on every rank (rank 0 alone hangs), and a
    tied weight must be gathered once or the checkpoint holds it twice. Spawned processes re-run a
    guard-less script, so `simulate` hides `__main__.__file__` while starting them.
  - Appendix G: LoRA alone does not move a tiny random Hub model (16-wide layers, 32,000-word
    vocabulary; loss stays near ln 32,000); with a trainable output layer, exact answers go from 0%
    to 13% in 25 s.
- **Decision:** ready, except the 2-GPU scaling measurement (T152) and the omni fine-tune (T154).

## 2026-12-25: chapters 22–23 on a laptop CPU (evaluation and serving)

- **Question:** do one harness and one server work across every model the earlier chapters made?
- **Change:** first runs of chapters 22–23 on the smoke checkpoints of chapters 06, 11 and 13–17.
- **Result:**
  - The first harness run gave WER 1.0 for speech and 0% for audio-video. Cause: the shared
    `runs/*-smoke` checkpoints had been overwritten by quick notebook runs (20–60 steps). After the
    fix and retraining: VQA 70%, WER 0.00 for both speech models, audio-video QA 72%,
    instruction following 88% (the same as Chapter 11).
  - Chapter 14's recognizer cannot read Chapter 17's built-in voice even when clean (reference
    WER 1.0), so `tts-intelligibility` reports that floor next to its score.
  - Batching: about 1,000 → 10,600 tokens per second from batch 1 to 16. Speculative decoding with
    an early-exit draft: 24 tokens in 13 target passes, output identical. int8: no change in
    instruction following; int4 (groups of 64): 88% → 87%.
  - The server stops audio within a few milliseconds of an interrupt (tests require < 200 ms).
- **Decision:** chapters 22–23 ready; the evaluation of the full `ch17/thinker-talker` artifact is
  pending (T141), and full-duplex serving is not part of the server yet.

## 2026-12-25: release R3 chapters 11–12 on a laptop CPU (Part II smoke runs)

- **Question:** can fine-tuning, LoRA, DPO and GRPO each show a measurable gain on a laptop?
- **Change:** first runs of chapters 11–12 from Chapter 06's smoke model (128 wide, 2 layers),
  Apple Silicon laptop CPU shared with other jobs, PyTorch 2.16.0.
- **Result:**
  - ch11: instruction-following score 0% → 88% after 600 steps (about 25 s). LoRA (r = 8) reaches
    82% on attention only and 83% on all linear layers, but only at a learning rate of 0.02:
    0.01 gives 35% to 45%, and 0.03 diverges.
  - ch12, first attempt: a cosine-decayed warm-up left the model at 33% greedy and 14% sampled
    accuracy, and both DPO and GRPO made it worse. With 600 warm-up steps, fine-tuning alone
    reaches 96%, leaving nothing for RL. A 300-step constant-rate warm-up (56% / 32%) works.
  - ch12: plain DPO collapses (56% → 20% to 29% greedy; the chosen answers lose log-probability
    too). DPO plus a fine-tuning term on the chosen answers stays near the warm-up (49% to 57%
    greedy, 35% to 40% sampled). GRPO, 120 steps: 64% greedy, 40% to 45% sampled.
  - The quick smoke-mode run found no pairs (a weak model is never right); pairs now fall back to
    the answer key's worked solution as the chosen answer.
  - Across five seeds, GRPO's sampled accuracy rose every time (+5 to +15 points); greedy accuracy
    moved from −2 to +19. The smoke test therefore checks sampled accuracy.
- **Decision:** release R3 is ready, except the GPU full runs (T132, T136), marked PENDING with
  owners and listed as pending artifacts.

## 2026-12-25: release R5 chapters 16–18 on a laptop CPU (Part IV smoke runs)

- **Question:** can each Part IV chapter show real learning on a laptop?
- **Change:** first runs of chapters 16–18, Apple Silicon laptop CPU shared with other jobs,
  PyTorch 2.16.0; all voices are the built-in tone voice.
- **Result:**
  - ch16: the image VQ-VAE reconstructs unseen scenes with error 0.0038 after 7 s; residual
    quantization in latent space: error 0.658 → 0.049 from 1 to 8 codebooks. The from-scratch speech
    codec first did not learn at all: batches padded with silence made the log-spectrum term swing;
    fixed-length crops and a 1e-3 floor fixed it (spectral loss 0.85 vs. 4.52 for silence). Extra
    codebooks add nothing after a minute of training: the decoder is the limit.
  - ch17: the Talker (delay pattern, 4 codebooks) first reached a low loss but generated poorly,
    because the text conditioning was padded to the batch's longest answer in training only (the
    same trap as ch14); a fixed `talker.cond_len` fixed it. 95% of unseen answers are then spoken
    frame-exact after 600 steps (19 s); first audio after about 6 ms on a CPU.
  - ch18: barge-in in simulation stops playback 60 ms after the user speaks. The duplex model
    answers 95% of unseen turns with the right word, exactly on its learned 0.3 s pause, and stops
    after a cut-in in a median 240 ms (3 frames).
- **Decision:** release R5 is ready, except the GPU full runs (T118, T124, T128), marked PENDING
  with owners and listed as pending artifacts.

## 2026-12-25: release R4 chapters 13–15 on a laptop CPU (quickstart V3 + V6, smoke parts)

- **Question:** can each Part III chapter show real learning on a laptop, and do the reused encoders
  match their reference implementations?
- **Change:** first runs of chapters 13–15, Apple Silicon laptop CPU (shared with other work),
  PyTorch 2.16.0. Bundled samples: 50 synthetic shape images, 30 LibriSpeech clips, 5 synthetic
  audio-video clips.
- **Result:**
  - ch13: a vision-language model trained from scratch (ViT 64 wide, 2 layers; language model 128
    wide) answers 77% of 213 questions on unseen images, up from 0%, in 1,500 steps (about a
    minute). Most errors are binding errors: right shapes, swapped colors.
  - ch13: our SigLIP2 tower equals `transformers` within 1e-5 (random weights); the real weights
    load and give 196 × 768 features.
  - ch14: the from-scratch log-mel filterbank equals Whisper's published one within 2e-9, and our
    Whisper encoder equals `transformers` within 1e-5. CTC recognition of synthetic tone speech:
    1.1% word error rate on 128 unseen utterances after 300 steps.
  - ch14: a speech-in language model on the frozen encoder first reached a low training loss but
    never stopped writing at answer time (word error rate above 100%). Cause: training padded each
    batch to its longest clip, so single clips at answer time looked different. A fixed 4-second
    window (`audio.window_seconds`, as Whisper uses 30) fixed it: 0% word error rate on unseen
    spoken commands after 500 steps. Transcribing random letter strings stayed at chance after 500
    steps: a tiny new model does not learn to point at one sound after another in that budget.
  - ch15: with time-aligned rotary positions and 2-second interleaving, picture-only questions
    reach 100%. The sound-only question varies from 50% to 100% between runs with the same
    settings, and questions needing both senses at once reach 41–56% (chance 25%). A small shape
    in one quadrant of the frame left every picture question at chance; drawing it large fixed
    that.
- **Decision:** release R4 is ready, except the GPU full runs (T104, T110, T114), which need
  `ch06/modern-base` (T083) first. All are marked PENDING with owners, and their artifacts are
  listed as pending in `artifacts/manifest.toml`.

## 2026-12-25: release R2 chapters 06–09 on a laptop CPU (quickstart V4 + V5)

- **Question:** do chapters 06–09 meet their smoke budgets, and does the scaling prediction hit
  its 5% target (SC-007)?
- **Change:** first runs of the new chapters, Apple Silicon laptop CPU, PyTorch 2.16.0.
- **Result:**
  - ch06 smoke: loss 7.65 to 4.50 (41% drop), validation 4.66 (Chapter 05: 4.91 on the same
    budget). KV-cache decoding matches the full forward pass and is 2.9x faster. 400-step
    ablation: rotary positions give the largest single gain (5.79 to 5.40); latent attention
    looked best (4.96), confirmed on a second seed, likely an initialization effect at this size.
  - ch07: the pipeline keeps 1,011 of 1,023 sample documents and catches every planted problem
    (2 exact copies, 1 near copy, 1 leaked question, spam, a fragment). Vectorized MinHash + LSH is
    about 8x faster than comparing all pairs at 400 documents.
  - ch08 CPU ladder (60 steps per rung): fused attention 1.21x, fused AdamW 1.32x, compile 1.15x
    (no gain on a CPU), bf16 skipped (emulated, about 30x slower on this CPU). Muon: 0.77x the
    speed but validation loss 5.44 versus 6.27 at equal steps; 4.89 versus 6.26 at 150 steps.
  - ch09: 5-point sweep (d_model 32 to 128), fit E = 0, A = 29.25, α = 0.067. Predicted 3.561
    for a 9.7x run (d_model 224); measured 3.570, error 0.2%. Seed spread at d_model 64: 0.09.
- **Decision:** release R2 is ready, except Chapter 10 and the GPU runs: ch06 full (T083), the
  ch07 1B cleaning run (T088), the ch08 GPU ladder (T094, SC-006) and the ch09 GPU sweep, each
  marked PENDING with an owner.

## 2026-12-24: release R1 smoke runs (quickstart V1 + V2)

- **Question:** do chapters 00–05 meet their smoke budgets, and does the text MVP work end to end?
- **Change:** first runs of the new chapters, from the repository root, on an Apple Silicon laptop
  CPU with PyTorch 2.16.0.
- **Result:**
  - `build_chapters --check` and `check_chapters`: pass (7 chapters and appendices).
  - ch01 smoke: spiral accuracy 0.996 in 3 s. Full config: accuracy 0.991 in 10 s (reference log
    saved).
  - ch02 smoke: 3,832 merges on 1 MB in 1 s, 3.29 bytes per token, exact round trip.
  - ch05 smoke: loss 7.64 to 4.81 (37% drop), validation 4.91, in 28 to 80 s.
  - `omni chat` on the ch05 smoke checkpoint writes English-like nonsense, as expected at this size.
  - Full CPU test suite: 248 passed in 127 s. GPT-2 compatibility test (network): logits match
    `transformers` within 1.4e-4.
  - The ch05 smoke config first dropped only 28%. Batch 32, 1,000 steps and learning rate 0.005
    give 37% with a clear margin over the 30% target.
- **Decision:** release R1 is ready, except the GPU full runs: ch05 (T073) and the ch02 32k
  tokenizer, both marked PENDING with owners.

## 2026-12-24: pilot chapter 03 timing baseline

- **Question:** does the pilot chapter meet the smoke-run budget on a laptop?
- **Change:** none (first run).
- **Result:** the full chapter runs in about 1.4 s on an Apple Silicon laptop CPU. Its 17 tests
  pass in 2.7 s. The fused attention kernel is 2.1× faster than the naive version (2.8 ms vs.
  1.3 ms, 4 × 256 tokens × 256 dimensions).
- **Decision:** keep the smoke budget at < 10 minutes per chapter. It leaves plenty of room.
