# Targets

Each row is a number that a spec acceptance scenario calls "documented". Reference runs measure
it. A chapter cannot be marked verified while its rows still say `pending`.

Columns: story and scenario (IT means the story's independent test), what is measured, the owner
chapter, the value, the run that measured it, and the date.

| Story | Scenario | Metric | Owner | Value | Source run | Date |
|---|---|---|---|---|---|---|
| US1 | S3 | validation loss target for the full pretraining run | ch05 | pending | | |
| US2 | IT | throughput, memory and loss range per efficiency technique | ch08 | pending | | |
| US2 | S2 | cumulative throughput factor over the naive baseline | ch08 | pending | | |
| US2 | S3 | scaling-law prediction tolerance for a 10× run | ch09 | ≤ 5% (measured 0.2% on the CPU sweep) | `chapters/ch09_scaling/expected/prediction.md` | 2026-12-25 |
| US3 | S1 | image question-answering score on the chapter set | ch13 | pending | | |
| US3 | S2 | word error rate range for spoken questions | ch14 | pending | | |
| US4 | S1 | speech codec reconstruction quality and bitrate | ch16 | pending | | |
| US4 | S2 | time to first spoken audio on one 24 GB GPU | ch17 | pending | | |
| US4 | S3 | time to stop or adapt after an interruption | ch18 | pending | | |
| US5 | IT | speedrun time and cost, per tier | ch24 | pending | | |
| US6 | S2 | math accuracy gain after reinforcement learning | ch12 | pending | | |
| US6 | S3 | allowed drop on text-only evaluations after omni tuning | ch21 | pending | | |
| US7 | S2 | memory reduction and quality tolerance after quantization | ch23 | pending | | |
| US8 | IT | multi-GPU scaling efficiency | ch10 | pending | | |
| US8 | S1 | throughput factor of the distributed capstone config | ch10 | pending | | |
| US8 | S3 | time to fine-tune an open omni model on one GPU | appG | pending | | |
