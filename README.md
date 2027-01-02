# Omni-from-Scratch

Learn to build a small but real **omni model** from scratch: one model that takes text, images,
audio and video, and answers in text and streaming speech.

You start with basic Python. You finish able to design, train, evaluate and ship an efficient
omni model. Every chapter runs on a laptop first and shows you how to scale up.

> **Status:** all 25 chapters (00–24) and appendices A–G are ready to run on a laptop. You can go
> from zero to a modern, efficient language model trained on one GPU or many, that follows
> instructions, learns from rewards, sees, hears, speaks and draws; then join every modality in one
> omni model, post-train it, score it, serve it, and rerun the whole pipeline with one command
> (`omni speedrun --tier smoke`). The GPU reference runs (the baseline and pro speedruns and each
> chapter's full config) are pending; see each chapter's `expected/PENDING`.

**New here? Start with the [learner roadmap](docs/roadmap.md):** the whole path on one page.

## Who this is for

| You are | Start here |
|---|---|
| **Beginner**: you know Python, little deep learning | Chapter 00, then read in order |
| **Practitioner**: you know PyTorch basics | Skim Part I, then jump to Part III |
| **Researcher**: you want a clean baseline to change | Chapter 24 (the speedrun), then the chapter you care about |
| **Contributor**: you want to add or fix a chapter | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Learning tracks

| Track | Hardware | What you run | Chapters |
|---|---|---|---|
| Laptop | 16 GB RAM, no GPU | Every chapter's smoke run (under 10 minutes each) | 00–09, 11–17, 20–24; optional: 10, 18, 19, appendix A, appendix G |
| Free cloud GPU | Colab or Kaggle (a T4) | Every chapter notebook: use the **Open in Colab / Kaggle** links on each chapter page ([setup](setup/cloud-notebooks.md)); the shorter full runs too, about 6 times slower than on a 24 GB GPU ([which ones](docs/roadmap.md#how-long-it-takes)) | as the laptop track, with faster runs |
| Single-GPU | one 24 GB GPU: your own, or rented (RTX 4090, L4, A10G; about US$0.40–1.00 an hour) | Full runs and the baseline capstone (≤ 24 h or ≤ US$50) | 00–09, 11–17, 19–24; optional: 10, 18, appendix A, appendix G |
| Scale-up | up to one 8×H100 node | Distributed chapters and the pro capstone (≤ 8 h or ≤ US$300) | 00–17, 19–24; optional: 18, appendix A, appendix G |
| Practitioner fast path | any | Build what matters for using and adapting omni models | 00, 06–09, 11–15, 22, 23, appendix G; optional: 01–05, 10, 16–21, 24 |

`omni doctor` recommends a track for your machine; each chapter's `chapter.toml` lists its tracks.

## Quick start

```bash
git clone https://github.com/truongpx396/Omni-from-scratch.git
cd Omni-from-scratch
uv sync --group dev                 # installs PyTorch and the test tools
uv run omni doctor                  # checks your machine and recommends a track
uv run omni speedrun --tier smoke   # the whole omni pipeline, S0 to S6, in minutes on a laptop
```

## Table of contents

Your time is reading, running the cells and the exercises; the [roadmap](docs/roadmap.md#how-long-it-takes)
adds the optional full runs and a weekly plan.

<!-- BEGIN GENERATED: chapter-table -->
| Part | # | Chapter | Your time | Main notebook | Summary script | All code |
|---|---|---|---|---|---|---|
| 0 | 00 | Setup and how to use this curriculum | 1 h | [main.ipynb](chapters/ch00_setup/main.ipynb) | [summary.py](chapters/ch00_setup/summary.py) | [folder](chapters/ch00_setup) |
| 0 | 01 | Tensors, autograd and the training loop | 4 h | [main.ipynb](chapters/ch01_autograd/main.ipynb) | [summary.py](chapters/ch01_autograd/summary.py) | [folder](chapters/ch01_autograd) |
| I | 02 | Text data and tokenization | 4 h | [main.ipynb](chapters/ch02_tokenization/main.ipynb) | [summary.py](chapters/ch02_tokenization/summary.py) | [folder](chapters/ch02_tokenization) |
| I | 03 | Attention from scratch ⭐ pilot | 3 h | [main.ipynb](chapters/ch03_attention/main.ipynb) | [summary.py](chapters/ch03_attention/summary.py) | [folder](chapters/ch03_attention) |
| I | 04 | A GPT model from scratch | 4 h | [main.ipynb](chapters/ch04_gpt/main.ipynb) | [summary.py](chapters/ch04_gpt/summary.py) | [folder](chapters/ch04_gpt) |
| I | 05 | Pretraining a tiny language model | 5 h | [main.ipynb](chapters/ch05_pretraining/main.ipynb) | [summary.py](chapters/ch05_pretraining/summary.py) | [folder](chapters/ch05_pretraining) |
| I | 06 | Modern architecture (RoPE, RMSNorm, SwiGLU, GQA, MLA, MoE, KV cache) | 6 h | [main.ipynb](chapters/ch06_modern_arch/main.ipynb) | [summary.py](chapters/ch06_modern_arch/summary.py) | [folder](chapters/ch06_modern_arch) |
| I | 07 | Data at scale | 5 h | [main.ipynb](chapters/ch07_data/main.ipynb) | [summary.py](chapters/ch07_data/summary.py) | [folder](chapters/ch07_data) |
| I | 08 | Efficiency on one GPU | 6 h | [main.ipynb](chapters/ch08_efficiency/main.ipynb) | [summary.py](chapters/ch08_efficiency/summary.py) | [folder](chapters/ch08_efficiency) |
| I | 09 | Scaling laws and experiment design | 4 h | [main.ipynb](chapters/ch09_scaling/main.ipynb) | [summary.py](chapters/ch09_scaling/summary.py) | [folder](chapters/ch09_scaling) |
| I | 10 | Multi-GPU and distributed training | 6 h | [main.ipynb](chapters/ch10_distributed/main.ipynb) | [summary.py](chapters/ch10_distributed/summary.py) | [folder](chapters/ch10_distributed) |
| II | 11 | Instruction tuning and LoRA | 5 h | [main.ipynb](chapters/ch11_sft_lora/main.ipynb) | [summary.py](chapters/ch11_sft_lora/summary.py) | [folder](chapters/ch11_sft_lora) |
| II | 12 | Preferences and reinforcement learning | 6 h | [main.ipynb](chapters/ch12_pref_rl/main.ipynb) | [summary.py](chapters/ch12_pref_rl/summary.py) | [folder](chapters/ch12_pref_rl) |
| III | 13 | Vision: images as tokens | 6 h | [main.ipynb](chapters/ch13_vision/main.ipynb) | [summary.py](chapters/ch13_vision/summary.py) | [folder](chapters/ch13_vision) |
| III | 14 | Audio: hearing speech | 6 h | [main.ipynb](chapters/ch14_audio/main.ipynb) | [summary.py](chapters/ch14_audio/summary.py) | [folder](chapters/ch14_audio) |
| III | 15 | Video: time and sync | 5 h | [main.ipynb](chapters/ch15_video/main.ipynb) | [summary.py](chapters/ch15_video/summary.py) | [folder](chapters/ch15_video) |
| IV | 16 | Discrete tokenizers for images and audio | 6 h | [main.ipynb](chapters/ch16_tokenizers_vq_codec/main.ipynb) | [summary.py](chapters/ch16_tokenizers_vq_codec/summary.py) | [folder](chapters/ch16_tokenizers_vq_codec) |
| IV | 17 | Speaking: streaming speech output | 6 h | [main.ipynb](chapters/ch17_speech_out/main.ipynb) | [summary.py](chapters/ch17_speech_out/summary.py) | [folder](chapters/ch17_speech_out) |
| IV | 18 | Full-duplex conversation | 5 h | [main.ipynb](chapters/ch18_duplex/main.ipynb) | [summary.py](chapters/ch18_duplex/summary.py) | [folder](chapters/ch18_duplex) |
| IV | 19 | Generating images inside the model | 5 h | [main.ipynb](chapters/ch19_imagegen/main.ipynb) | [summary.py](chapters/ch19_imagegen/summary.py) | [folder](chapters/ch19_imagegen) |
| V | 20 | Unified omni architecture and training curriculum | 6 h | [main.ipynb](chapters/ch20_omni/main.ipynb) | [summary.py](chapters/ch20_omni/summary.py) | [folder](chapters/ch20_omni) |
| V | 21 | Omni post-training and safety | 5 h | [main.ipynb](chapters/ch21_omni_posttrain/main.ipynb) | [summary.py](chapters/ch21_omni_posttrain/summary.py) | [folder](chapters/ch21_omni_posttrain) |
| V | 22 | Evaluation done right | 4 h | [main.ipynb](chapters/ch22_eval/main.ipynb) | [summary.py](chapters/ch22_eval/summary.py) | [folder](chapters/ch22_eval) |
| V | 23 | Inference, quantization and serving | 5 h | [main.ipynb](chapters/ch23_inference_serving/main.ipynb) | [summary.py](chapters/ch23_inference_serving/summary.py) | [folder](chapters/ch23_inference_serving) |
| V | 24 | Capstone: the omni speedrun | 4 h | [main.ipynb](chapters/ch24_capstone/main.ipynb) | [summary.py](chapters/ch24_capstone/summary.py) | [folder](chapters/ch24_capstone) |
<!-- END GENERATED: chapter-table -->

| Appendix | Title | All code |
|---|---|---|
| A | Framework (PyTorch) primer | [folder](appendix/A_pytorch_primer) |
| B | Math refresher | [folder](appendix/B_math) |
| C | References | [folder](appendix/C_references) |
| D | Troubleshooting | [folder](appendix/D_troubleshooting) |
| E | Hardware and cloud cost guide | [folder](appendix/E_hardware_cost) |
| F | Glossary | [folder](appendix/F_glossary) |
| G | Practitioner path: fine-tune open omni models | [folder](appendix/G_practitioner_finetune_open_omni) |

## More

- [Curated open-source resources](docs/resources.md)
- [Leaderboard](LEADERBOARD.md) for capstone speedruns
- [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## Licensing

Code is licensed under [Apache-2.0](LICENSE). Curriculum prose is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each dataset and reused pretrained
component keeps its own license, listed in its dataset card (`data/cards/`) or in
`omni/components.toml`.
