# Learner roadmap: from zero to pro

This page shows the whole path on one screen. You start with basic Python. You finish with your
own omni model that sees, hears and speaks.

## The map

```mermaid
flowchart TD
    P0["Part 0: Start<br/>setup, tensors, training loop"] --> P1["Part I: Language backbone<br/>tokens, attention, GPT, speed, scale"]
    P1 --> P2["Part II: Assistant<br/>instruction tuning, preferences"]
    P1 --> P3["Part III: Perception<br/>images, audio, video in"]
    P3 --> P4["Part IV: Generation<br/>speech and images out"]
    P2 --> P5["Part V: Omni<br/>one model, evaluation, serving"]
    P4 --> P5
    P5 --> CAP(["Capstone: omni speedrun"])
    classDef raw fill:#d9f2d9,stroke:#2e7d32
    classDef step fill:#dbe9ff,stroke:#1565c0
    classDef model fill:#fff3bf,stroke:#f9a825
    classDef reward fill:#ffe0c2,stroke:#ef6c00
    classDef out fill:#ecdcff,stroke:#6a1b9a
    class P0 raw
    class P1 model
    class P2 reward
    class P3,P4 step
    class P5,CAP out
```

## Every chapter

Two kinds of time, kept apart:

- **Your time:** reading, running the cells and doing the exercises. Estimates until the pilot
  study measures them; the feedback form at the end of each chapter asks for yours.
- **Full run:** optional. The machine trains while you do something else. Hours are for one rented
  GeForce 4090 with 24 GB, about 40 cents an hour. An L4 or A10G takes about 1.4 times as long. A free T4 on
  Colab or Kaggle takes about 6 times as long, in fp16. Every chapter's smoke run works on a
  laptop, and every notebook runs on a free Colab or Kaggle notebook.

<!-- BEGIN GENERATED: roadmap-table -->
| Part | # | Chapter | What it gives you | Your time | Full run (optional, machine time) |
|---|---|---|---|---|---|
| 0 | 00 | Setup and how to use this curriculum | a working machine and a chosen track | 1 h | none |
| 0 | 01 | Tensors, autograd and the training loop | you can build and train a tiny network by hand | 4 h | 3 minutes on a laptop |
| I | 02 | Text data and tokenization | your own tokenizer that turns text into numbers | 4 h | 3 hours on a laptop |
| I | 03 | Attention from scratch ⭐ pilot | the core layer of every modern model, checked against PyTorch | 3 h | none |
| I | 04 | A GPT model from scratch | a complete language model you can count and sample from | 4 h | none |
| I | 05 | Pretraining a tiny language model | a model that writes readable sentences | 5 h | 3 hours on a 24 GB GPU · free T4: ~19 hours |
| I | 06 | Modern architecture (RoPE, RMSNorm, SwiGLU, GQA, MLA, MoE, KV cache) | the upgrades every current model uses, each one measured | 6 h | 3 hours on a 24 GB GPU · free T4: ~19 hours |
| I | 07 | Data at scale | a clean, deduplicated, well-mixed training set | 5 h | none |
| I | 08 | Efficiency on one GPU | training that runs at least three times faster | 6 h | 30 minutes on a 24 GB GPU · free T4: ~3 hours |
| I | 09 | Scaling laws and experiment design | small runs that predict big ones | 4 h | 2 hours on a 24 GB GPU · free T4: ~13 hours |
| I | 10 | Multi-GPU and distributed training | training split across many GPUs | 6 h | 1 hour on 2 GPUs · Kaggle T4 x2: ~6 hours |
| II | 11 | Instruction tuning and LoRA | a base model turned into a chat assistant | 5 h | 4 hours on a 24 GB GPU · free T4: ~25 hours |
| II | 12 | Preferences and reinforcement learning | an assistant that improves from feedback and rewards | 6 h | 6 hours on a 24 GB GPU · rent a GPU |
| III | 13 | Vision: images as tokens | a tiny model that answers questions about images | 6 h | 6 hours on a 24 GB GPU · rent a GPU |
| III | 14 | Audio: hearing speech | a model that understands spoken questions | 6 h | 8 hours on a 24 GB GPU · rent a GPU |
| III | 15 | Video: time and sync | a model that uses both frames and sound | 5 h | 6 hours on a 24 GB GPU · rent a GPU |
| IV | 16 | Discrete tokenizers for images and audio | your own image tokenizer and speech codec | 6 h | 12 hours on a 24 GB GPU · rent a GPU |
| IV | 17 | Speaking: streaming speech output | a model that answers out loud, fast | 6 h | 8 hours on a 24 GB GPU · rent a GPU |
| IV | 18 | Full-duplex conversation | a model that listens while it speaks and handles interruptions | 5 h | 12 hours on a 24 GB GPU · rent a GPU |
| IV | 19 | Generating images inside the model | a model that can also draw small images | 5 h | 6 hours on a 24 GB GPU · rent a GPU |
| V | 20 | Unified omni architecture and training curriculum | one model for every input, trained in stages | 6 h | 12 hours on a 24 GB GPU · rent a GPU |
| V | 21 | Omni post-training and safety | an omni assistant that stays good at text | 5 h | 6 hours on a 24 GB GPU · rent a GPU |
| V | 22 | Evaluation done right | an honest report card across every modality | 4 h | none |
| V | 23 | Inference, quantization and serving | a fast, small model behind a voice and image demo | 5 h | none |
| V | 24 | Capstone: the omni speedrun | the whole omni model, rebuilt with one command | 4 h | 24 hours on a 24 GB GPU · rent a GPU |
| App. | A | PyTorch primer | the PyTorch this course uses, in one sitting | 1 h | none |
| App. | G | Fine-tune an open omni model | an open omni model fine-tuned with LoRA, and a way to tell if it helped | 2 h | 2 hours on a 24 GB GPU · not on a T4 |
<!-- END GENERATED: roadmap-table -->

Each chapter's **At a glance** table gives the same times in full, with the GPUs and prices.

Appendices: A, PyTorch primer. B, math refresher. C, references. D, troubleshooting. E, hardware
and cost. F, glossary. G, fine-tuning existing open omni models.

## The four tracks

- **Laptop track:** every chapter, smoke runs only. You learn every idea without a GPU.
- **Single-GPU track:** every chapter except 10, with full runs on one 24 GB GPU. You finish with the baseline capstone.
- **Scale-up track:** everything, including Chapter 10 and the pro capstone on up to 8 H100 GPUs.
- **Practitioner fast path:** skim Chapters 00 to 05. Then read 06, 08, 11, and 13 to 24, plus
  appendix G.

## How long it takes

<!-- BEGIN GENERATED: pace-table -->
| | Chapters 00 to 05 | All 25 chapters |
|---|---|---|
| **Your time** | about 21 hours | about 122 hours |
| At 3 hours a week | 7 weeks | about 9 months |
| At 5 hours a week | 5 weeks | about 6 months |
| At 10 hours a week | 3 weeks | about 3 months |

Full runs are optional machine time on top: about 120 hours of GPU time on rented 24 GB GPUs, about
48 dollars at 4090 prices, of which the capstone is 24. A free T4 is about 6 times slower than a
4090. Within Kaggle's 30 free GPU hours a week it fits the full runs of chapters 05, 06, 08, 09 and
11.
<!-- END GENERATED: pace-table -->

After Chapter 05 you have a text model that writes sentences. Every track takes about the same
study time: the tracks differ in what you run, not in what you read.
