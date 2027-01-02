# Reference runs: the runbook

Every chapter marked `drafted` waits on a full run. Each chapter's `expected/PENDING` names the
task and the command; this page puts them in order, with hardware and cost, so one rented GPU can
work through the list.

## Hardware and cost

- **One 24 GB GPU (RTX 4090 class), about US$0.40 an hour** (the rate in `omni/core/estimate.py`).
  About 120 GPU hours for every chapter plus the capstone baseline: roughly US$50. Rented GPUs bill
  by the hour while the machine is on, so stop it between waves.
- **Chapter 10** needs two GPUs. Kaggle's free 2 × T4 is enough for its multi-GPU numbers.
- **The pro capstone** (task T176) needs 8 × H100 for up to 8 hours: at most US$300.
- **Chapters 02 and 07** run on a CPU (tokenizer and data pipeline): any machine.

## Settings for every run

- Add `precision.dtype=auto` to each `omni train` command: bf16 on a 4090, fp16 with a loss scaler
  on a T4. The configs default to fp32, which was 2.9 to 3.5 times slower on a T4.
- Keep `runs/` on a disk that survives the machine, and add `train.save_every=250`. If the machine
  stops, run the same command with `--resume auto`.
- Log each run in `dev/LOG.md`: date, hardware, wall-clock hours, cost.

## Order: each wave needs the artifacts of the one before

Hours are the 4090 estimates from each `chapter.toml`.

| Wave | Chapter (task) | Hours | Needs | Command (see the chapter's `expected/PENDING`) |
|---|---|---|---|---|
| 1 | ch05 (T073) | 3 | — | `omni data fineweb-sample --config chapters/ch05_pretraining/configs/data.toml`, then `omni train pretrain --config chapters/ch05_pretraining/configs/full.toml` |
| 1 | ch06 (T083) | 3 | — | `omni train pretrain-modern --config chapters/ch06_modern_arch/configs/full.toml` |
| 1 | ch08 (T094) | 0.5 | — | `omni bench all --config chapters/ch08_efficiency/configs/full.toml --device cuda` |
| 1 | ch09 | 2 | — | `uv run python chapters/ch09_scaling/summary.py --config chapters/ch09_scaling/configs/full.toml --device cuda --check` |
| 1 | ch16 (T118) | 12 | — | `omni train codec --config chapters/ch16_tokenizers_vq_codec/configs/full.toml`, then `omni train vq --config chapters/ch16_tokenizers_vq_codec/configs/vq_image_full.toml` |
| 1 | appendix G (T154) | 2 | — | see `appendix/G_practitioner_finetune_open_omni/expected/PENDING` |
| 2 | ch11 (T132) | 4 | ch06/modern-base | see `chapters/ch11_sft_lora/expected/PENDING` |
| 2 | ch13 (T104) | 6 | ch06/modern-base | `omni train vlm-sft --config chapters/ch13_vision/configs/full.toml` |
| 2 | ch14 (T110) | 8 | ch06/modern-base | `omni train speech-in-sft --config chapters/ch14_audio/configs/full.toml` |
| 2 | ch19 (T158) | 6 | ch16/vq-image, ch06/modern-base | see `chapters/ch19_imagegen/expected/PENDING` |
| 3 | ch12 (T136) | 6 | ch11/sft-tiny | see `chapters/ch12_pref_rl/expected/PENDING` |
| 3 | ch15 (T114) | 6 | ch14/speech-in | see `chapters/ch15_video/expected/PENDING` |
| 3 | ch17 (T124) | 8 | ch14/speech-in | see `chapters/ch17_speech_out/expected/PENDING` |
| 4 | ch18 (T128) | 12 | ch17/thinker-talker | see `chapters/ch18_duplex/expected/PENDING` |
| 4 | ch20 (T163) | 12 | ch15/av-tiny, ch17/thinker-talker | see `chapters/ch20_omni/expected/PENDING` |
| 4 | ch22 (T141) | minutes | ch17/thinker-talker | evaluate the artifact; see `chapters/ch22_eval/expected/PENDING` |
| 5 | ch21 (T167) | 6 | ch20/omni-base | see `chapters/ch21_omni_posttrain/expected/PENDING` |
| any | ch24 baseline (T175) | ≤ 24 | — | `omni speedrun --tier baseline`; confirm ≤ 24 h or ≤ US$50 and first audio < 1 s |
| any | ch24 from scratch (T177) | ≤ 24 | — | `omni speedrun --tier baseline --from-scratch` |
| any | Spanish (T180) | ? | — | `omni speedrun --config speedrun/configs/spanish.toml` |

## After each run

1. Copy the run's `log.jsonl` to the chapter's `expected/reference_log.jsonl`, and write the
   measured results in `expected/outputs.md`. Delete `expected/PENDING`.
2. Fill the chapter's rows in `docs/targets.md` (value, source run, date). Only numbers from the
   run: nothing estimated.
3. Publish the artifact the chapter produces: upload the checkpoint folder (for example to the
   Hugging Face Hub), then let `tools/publish_artifact.py` fill its entry in
   `artifacts/manifest.toml` (status, URLs, file checksums, `config_sha`):
   `python tools/publish_artifact.py <id> <checkpoint folder> --url <where you uploaded it>
   --data-version <version> --verify`. With `--verify` it downloads the files back and checks
   them, so `omni fetch <id>` is known to work.
4. When a chapter's targets are all measured, set `status = "verified"` in its `chapter.toml`.

## What a free T4 can and cannot give

With `precision.dtype=auto` a T4 trains in fp16. Measured on Colab's T4 (2027-01-01), training
steps of the Chapter 05 and 06 full-size models ran at 51,786 and 18,387 tokens a second: 3.5 and
2.9 times fp32. Quality matched fp32: the Chapter 05 and 06 smoke runs (1,000 steps, two seeds)
ended within -0.012 to +0.030 of fp32's validation loss, less than the 0.04 to 0.11 spread between
seeds, with no skipped updates. Full-length runs in fp16 have not been compared yet. Its numbers
are still T4 numbers:

- **Fine on a T4:** chapter 10's real two-GPU tests and scaling efficiency (Kaggle 2 × T4), and
  quality results that do not depend on the hardware, if the run fits in 16 GB per GPU. Measured
  on Kaggle's two T4s (2027-01-02), Chapter 10's model in fp16 with batches of 16: steps 50 to
  200 took 55.5 s per rank with DDP and with FSDP, against 48.7 to 52.5 s on one GPU. That is a
  1.75 to 1.89 times speed-up, around the 1.8 times that `test_multigpu.py` asks of the reference
  GPUs; the one-GPU time varies by about 8% between runs.
- **Needs the reference GPU:** chapter 08's speed-up table (bf16 and fused kernels on newer GPUs),
  chapter 17's first-audio time "on one 24 GB GPU", the capstone's time and cost per tier, and the
  pro run.
