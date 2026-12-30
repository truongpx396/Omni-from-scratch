# Quickstart & Validation Guide

These scenarios prove the curriculum works end to end. Each maps to user stories (US) and success
criteria (SC) in [spec.md](./spec.md). Commands follow [contracts/cli.md](./contracts/cli.md).

## Prerequisites

- Python 3.12, `uv` installed, git, ~10 GB free disk (laptop track) or ~200 GB (single-GPU full
  runs).
- Optional: one 24 GB NVIDIA GPU (baseline tier), or one 8×H100 node (pro tier).

```bash
git clone <repo-url> omni-from-scratch && cd omni-from-scratch
uv sync --group dev                       # laptop install (core packages are always installed)
omni doctor                               # prints hardware + recommended track
```

**Expected**: `omni doctor` reports the PyTorch version, the accelerator (cpu/mps/cuda), and the
recommended track, and exits 0.

---

## V1. Repository integrity (maintainers, every PR)

```bash
python tools/build_chapters.py --check    # notebooks/READMEs/summaries/library match sources
python tools/check_chapters.py            # anatomy, ownership, licenses, references, freshness
uv run pytest -m "not gpu and not multigpu and not net and not slow"   # slow: weekly workflow
```

**Expected**: all three exit 0. Any missing anatomy part is named explicitly (US9, FR-038,
SC-002).

## V2. Zero → first text model on a laptop (US1, SC-001, SC-003)

```bash
uv run python chapters/ch01_autograd/summary.py --config chapters/ch01_autograd/configs/smoke.toml
uv run python chapters/ch02_tokenization/summary.py --config chapters/ch02_tokenization/configs/smoke.toml
uv run python chapters/ch05_pretraining/summary.py --config chapters/ch05_pretraining/configs/smoke.toml
omni chat --ckpt runs/ch05-smoke/checkpoints/last --prompt "The history of"
```

**Expected**: each run finishes in < 10 min on CPU. The tokenizer round-trip test passes.
ch05 loss decreases and matches `expected/outputs.md`. The chat replies (gibberish-level quality
is acceptable for smoke).

## V3. Start any chapter standalone (SC-010)

```bash
omni fetch ch06/modern-base   # boundary_in of ch13
uv run python chapters/ch13_vision/summary.py --config chapters/ch13_vision/configs/smoke.toml
```

**Expected**: the checksum is verified, and ch13 runs without any earlier chapter having been run.
Until `ch06/modern-base` is published (task T083), `omni fetch` reports it as pending; the ch13
smoke run does not need it (it trains its own small language model on synthetic scenes).

## V4. Efficiency is measured (US2, SC-006)

```bash
omni bench all --config chapters/ch08_efficiency/configs/full.toml --device cuda   # GPU
```

**Expected**: a table of throughput, memory, and validation loss per technique vs. the naive
ch05 baseline. Cumulative speed-up ≥ 3× at equal-or-better loss on the reference GPU.

## V5. Scaling-law prediction (US2, SC-007)

```bash
# five tiny runs, a power-law fit, a prediction for 10x the compute, then that run as a check
uv run python chapters/ch09_scaling/summary.py --config chapters/ch09_scaling/configs/sweep.toml --check
# or fit sweeps you already ran
uv run python chapters/ch09_scaling/summary.py --config chapters/ch09_scaling/configs/sweep.toml \
    --fit runs/ch09-sweep/sweep.jsonl --predict 10x
```

**Expected**: the predicted loss of the 10× run is within 5% of the measured one (reference log
provided).

## V6. Perception and speech (US3, US4, SC-005)

```bash
omni chat --ckpt artifact:ch14/speech-in --audio data/samples/audio/1272-141231-0013.wav  # speech in → text
omni serve --ckpt artifact:ch17/thinker-talker --port 8000                # open http://127.0.0.1:8000
```

**Expected**: correct text answer to the spoken question, and a transcript with WER within the
documented range. In the demo, the spoken answer streams, the `turn.done` event reports
`first_audio_ms` < 1000 on the reference GPU, and barge-in stops playback within 200 ms.
Until those artifacts are published (tasks T110, T124), use the chapters' smoke checkpoints:
`runs/ch14-speech-lm/checkpoints/last` with a spoken command, and `runs/ch17-smoke/checkpoints/last`
with `--speak` and the trained phrasing ("opposite of up").

## V7. Capstone speedrun (US5, SC-003, SC-004)

```bash
omni speedrun --tier smoke                 # laptop: end to end < 30 min
omni speedrun --tier baseline              # 1×24 GB GPU: ≤ 24 h or ≤ US$50
omni speedrun --tier pro                   # 8×H100: ≤ 8 h or ≤ US$300
omni speedrun --tier baseline --from-scratch   # all-from-scratch mode (FR-042)
omni submit runs/<speedrun-id>/report.json
```

**Expected**: `report.json` validates against
[contracts/report-card.schema.json](./contracts/report-card.schema.json). It has scores for text,
vision, speech_in, speech_out, and omni, plus first-audio latency, time, and cost. The pro-tier
scores exceed the baseline on every modality. `omni submit` writes
`leaderboard/entries/<id>.json`.

## V8. Post-training gains (US6)

```bash
omni train sft  --config chapters/ch11_sft_lora/configs/full.toml
omni train grpo --config chapters/ch12_pref_rl/configs/full.toml
omni eval --config chapters/ch12_pref_rl/configs/eval.toml --ckpt runs/<grpo-run>/checkpoints/last
```

**Expected**: the instruction-following eval improves after SFT, and the GSM8K-mini accuracy
improves after GRPO by the documented margin.

## V9. Ship it (US7)

```bash
omni quantize --ckpt artifact:speedrun/baseline/S5 --mode int4
omni eval --ckpt runs/<quant-run>/ --tasks core-mini,vqa-mini,wer-librispeech-mini
omni serve --ckpt runs/<quant-run>/ --quant int4
```

**Expected**: memory drops by the documented factor, quality loss stays within tolerance, and the
demo works on a laptop (CPU/MPS) at reduced speed.
Until `speedrun/baseline/S5` is published (task T175), quantize a smoke checkpoint instead, such
as `runs/ch06-smoke/checkpoints/last`, and evaluate it with `--tasks core-mini`.

## V10. Scale-up (US8)

```bash
torchrun --nproc_per_node=2 -m omni.cli.main train pretrain --config chapters/ch10_distributed/configs/fsdp.toml
uv run python chapters/ch10_distributed/summary.py \
    --config chapters/ch10_distributed/configs/smoke.toml --world-size 4      # CPU walkthrough
omni plan --gpu h100-80gb --hours 8
```

**Expected**: scaling efficiency is at or above the documented value on 2+ GPUs. The CPU
simulation runs with no GPU. The planner prints model size, tokens, time, and cost.

## V11. Docs site

```bash
uv sync --group docs && uv run zensical build
```

**Expected**: the site builds with every published chapter page, Mermaid diagrams render, and
there are no broken internal links.
