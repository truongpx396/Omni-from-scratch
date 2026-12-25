# Omni-from-Scratch

Learn to build a small but real **omni model** from scratch: one model that takes text, images,
audio and video, and answers in text and streaming speech.

You start with basic Python. You finish able to design, train, evaluate and ship an efficient
omni model. Every chapter runs on a laptop first and shows you how to scale up.

> **Status:** Parts 0 and I (chapters 00–09 except 10), Part II (chapters 11–12: fine-tuning, LoRA,
> DPO and GRPO), Part III (chapters 13–15: vision, audio and video) and Part IV (chapters 16–18:
> codecs, speaking and full duplex) are ready, and so are chapters 22–23 of Part V (evaluation and
> serving), with appendices A–D and F. You can go from zero to a modern, efficient language model
> that follows instructions, learns from rewards, sees, hears and speaks, then score it on every
> modality and serve it from a local voice demo. Chapter 10 (many GPUs), chapters 19–21 and the
> capstone arrive in releases (see [the plan](specs/001-omni-learning-curriculum/plan.md)).

**New here? Start with the [learner roadmap](docs/roadmap.md):** the whole path on one page.

## Who this is for

| You are | Start here |
|---|---|
| **Beginner**: you know Python, little deep learning | Chapter 00, then read in order |
| **Practitioner**: you know PyTorch basics | Skim Part I, then jump to Part III |
| **Researcher**: you want a clean baseline to change | Chapter 24 (the speedrun), then the chapter you care about |
| **Contributor**: you want to add or fix a chapter | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Learning tracks

| Track | Hardware | What you run |
|---|---|---|
| Laptop | 16 GB RAM, no GPU | Every chapter's smoke run (under 10 minutes each) |
| Free cloud GPU | Colab or Kaggle (a T4) | Every chapter notebook: use the **Open in Colab / Kaggle** links on each chapter page ([setup](setup/cloud-notebooks.md)) |
| Single-GPU | one 24 GB GPU | Full runs and the baseline capstone (≤ 24 h or ≤ US$50) |
| Scale-up | up to one 8×H100 node | Distributed chapters and the pro capstone (≤ 8 h or ≤ US$300) |
| Practitioner fast path | any | The chapters marked "required" for practitioners |

## Quick start

```bash
git clone https://github.com/truongpx396/Omni-from-scratch.git
cd Omni-from-scratch
uv sync --group dev                 # installs PyTorch and the test tools
uv run pytest chapters/ch03_attention   # the pilot chapter's tests
```

## Table of contents

| Part | # | Chapter | Main notebook | Summary script | All code |
|---|---|---|---|---|---|
| 0 | 00 | Setup and how to use this curriculum | [main.ipynb](chapters/ch00_setup/main.ipynb) | [summary.py](chapters/ch00_setup/summary.py) | [folder](chapters/ch00_setup) |
| 0 | 01 | Tensors, autograd and the training loop | [main.ipynb](chapters/ch01_autograd/main.ipynb) | [summary.py](chapters/ch01_autograd/summary.py) | [folder](chapters/ch01_autograd) |
| I | 02 | Text data and tokenization | [main.ipynb](chapters/ch02_tokenization/main.ipynb) | [summary.py](chapters/ch02_tokenization/summary.py) | [folder](chapters/ch02_tokenization) |
| I | 03 | Attention from scratch ⭐ pilot | [main.ipynb](chapters/ch03_attention/main.ipynb) | [summary.py](chapters/ch03_attention/summary.py) | [folder](chapters/ch03_attention) |
| I | 04 | A GPT model from scratch | [main.ipynb](chapters/ch04_gpt/main.ipynb) | [summary.py](chapters/ch04_gpt/summary.py) | [folder](chapters/ch04_gpt) |
| I | 05 | Pretraining a tiny language model | [main.ipynb](chapters/ch05_pretraining/main.ipynb) | [summary.py](chapters/ch05_pretraining/summary.py) | [folder](chapters/ch05_pretraining) |
| I | 06 | Modern architecture (RoPE, RMSNorm, SwiGLU, GQA, MLA, MoE, KV cache) | [main.ipynb](chapters/ch06_modern_arch/main.ipynb) | [summary.py](chapters/ch06_modern_arch/summary.py) | [folder](chapters/ch06_modern_arch) |
| I | 07 | Data at scale | [main.ipynb](chapters/ch07_data/main.ipynb) | [summary.py](chapters/ch07_data/summary.py) | [folder](chapters/ch07_data) |
| I | 08 | Efficiency on one GPU | [main.ipynb](chapters/ch08_efficiency/main.ipynb) | [summary.py](chapters/ch08_efficiency/summary.py) | [folder](chapters/ch08_efficiency) |
| I | 09 | Scaling laws and experiment design | [main.ipynb](chapters/ch09_scaling/main.ipynb) | [summary.py](chapters/ch09_scaling/summary.py) | [folder](chapters/ch09_scaling) |
| I | 10 | Multi-GPU and distributed training | [main.ipynb](chapters/ch10_distributed/main.ipynb) | [summary.py](chapters/ch10_distributed/summary.py) | [folder](chapters/ch10_distributed) |
| II | 11 | Instruction tuning and LoRA | [main.ipynb](chapters/ch11_sft_lora/main.ipynb) | [summary.py](chapters/ch11_sft_lora/summary.py) | [folder](chapters/ch11_sft_lora) |
| II | 12 | Preferences and reinforcement learning | [main.ipynb](chapters/ch12_pref_rl/main.ipynb) | [summary.py](chapters/ch12_pref_rl/summary.py) | [folder](chapters/ch12_pref_rl) |
| III | 13 | Vision: images as tokens | [main.ipynb](chapters/ch13_vision/main.ipynb) | [summary.py](chapters/ch13_vision/summary.py) | [folder](chapters/ch13_vision) |
| III | 14 | Audio: hearing speech | [main.ipynb](chapters/ch14_audio/main.ipynb) | [summary.py](chapters/ch14_audio/summary.py) | [folder](chapters/ch14_audio) |
| III | 15 | Video: time and sync | [main.ipynb](chapters/ch15_video/main.ipynb) | [summary.py](chapters/ch15_video/summary.py) | [folder](chapters/ch15_video) |
| IV | 16 | Discrete tokenizers for images and audio | [main.ipynb](chapters/ch16_tokenizers_vq_codec/main.ipynb) | [summary.py](chapters/ch16_tokenizers_vq_codec/summary.py) | [folder](chapters/ch16_tokenizers_vq_codec) |
| IV | 17 | Speaking: streaming speech output | [main.ipynb](chapters/ch17_speech_out/main.ipynb) | [summary.py](chapters/ch17_speech_out/summary.py) | [folder](chapters/ch17_speech_out) |
| IV | 18 | Full-duplex conversation | [main.ipynb](chapters/ch18_duplex/main.ipynb) | [summary.py](chapters/ch18_duplex/summary.py) | [folder](chapters/ch18_duplex) |
| IV | 19 | Generating images inside the model | [main.ipynb](chapters/ch19_imagegen/main.ipynb) | [summary.py](chapters/ch19_imagegen/summary.py) | [folder](chapters/ch19_imagegen) |
| V | 20 | Unified omni architecture and training curriculum | [main.ipynb](chapters/ch20_omni/main.ipynb) | [summary.py](chapters/ch20_omni/summary.py) | [folder](chapters/ch20_omni) |
| V | 21 | Omni post-training and safety | [main.ipynb](chapters/ch21_omni_posttrain/main.ipynb) | [summary.py](chapters/ch21_omni_posttrain/summary.py) | [folder](chapters/ch21_omni_posttrain) |
| V | 22 | Evaluation done right | [main.ipynb](chapters/ch22_eval/main.ipynb) | [summary.py](chapters/ch22_eval/summary.py) | [folder](chapters/ch22_eval) |
| V | 23 | Inference, quantization and serving | [main.ipynb](chapters/ch23_inference_serving/main.ipynb) | [summary.py](chapters/ch23_inference_serving/summary.py) | [folder](chapters/ch23_inference_serving) |
| V | 24 | Capstone: the omni speedrun | [main.ipynb](chapters/ch24_capstone/main.ipynb) | [summary.py](chapters/ch24_capstone/summary.py) | [folder](chapters/ch24_capstone) |

| Appendix | Title | All code |
|---|---|---|
| A | Framework (PyTorch) primer | [folder](appendix/A_pytorch_primer) |
| B | Math refresher | [folder](appendix/B_math) |
| C | References | [folder](appendix/C_references) |
| D | Troubleshooting | [folder](appendix/D_troubleshooting) |
| E | Hardware and cloud cost guide | [folder](appendix/E_hardware_cost) |
| F | Glossary | [folder](appendix/F_glossary) |
| G | Practitioner path: fine-tune open omni models | [folder](appendix/G_practitioner_finetune_open_omni) |

Links to chapters that do not exist yet will work once those chapters are released.

## More

- [Curated open-source resources](docs/resources.md)
- [Leaderboard](LEADERBOARD.md) for capstone speedruns
- [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## Licensing

Code is licensed under [Apache-2.0](LICENSE). Curriculum prose is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each dataset and reused pretrained
component keeps its own license, listed in its dataset card (`data/cards/`) or in
`omni/components.toml`.
