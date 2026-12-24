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

Hours are study time, including exercises. Hardware is what the full run needs. Every chapter's
smoke run works on a laptop.

| Part | # | Chapter | What it gives you | Hours | Full run |
|---|---|---|---|---|---|
| 0 | 00 | Setup | a working machine and a chosen track | 1 | laptop |
| 0 | 01 | Tensors, autograd and the training loop | you can build and train a tiny network by hand | 4 | laptop |
| I | 02 | Text data and tokenization | your own tokenizer that turns text into numbers | 4 | laptop |
| I | 03 | Attention from scratch ⭐ pilot | the core layer of every modern model, checked against PyTorch | 3 | laptop |
| I | 04 | A GPT model from scratch | a complete language model you can count and sample from | 4 | laptop |
| I | 05 | Pretraining a tiny language model | a model that writes readable sentences | 5 | 24 GB GPU |
| I | 06 | Modern architecture | the upgrades every current model uses, each one measured | 6 | 24 GB GPU |
| I | 07 | Data at scale | a clean, deduplicated, well-mixed training set | 5 | laptop |
| I | 08 | Efficiency on one GPU | training that runs at least three times faster | 6 | 24 GB GPU |
| I | 09 | Scaling laws and experiment design | small runs that predict big ones | 4 | 24 GB GPU |
| I | 10 | Multi-GPU and distributed training | training split across many GPUs | 6 | multi-GPU |
| II | 11 | Instruction tuning and low-rank adapters | a base model turned into a chat assistant | 5 | 24 GB GPU |
| II | 12 | Preferences and reinforcement learning | an assistant that improves from feedback and rewards | 6 | 24 GB GPU |
| III | 13 | Vision: images as tokens | a tiny model that answers questions about images | 6 | 24 GB GPU |
| III | 14 | Audio: hearing speech | a model that understands spoken questions | 6 | 24 GB GPU |
| III | 15 | Video: time and sync | a model that uses both frames and sound | 5 | 24 GB GPU |
| IV | 16 | Discrete tokenizers for images and audio | your own image tokenizer and speech codec | 6 | 24 GB GPU |
| IV | 17 | Speaking: streaming speech output | a model that answers out loud, fast | 6 | 24 GB GPU |
| IV | 18 | Full-duplex conversation | a model that listens while it speaks and handles interruptions | 5 | 24 GB GPU |
| IV | 19 | Generating images inside the model | a model that can also draw small images | 5 | 24 GB GPU |
| V | 20 | Unified omni architecture | one model for every input, trained in stages | 6 | 24 GB GPU |
| V | 21 | Omni post-training and safety | an omni assistant that stays good at text | 5 | 24 GB GPU |
| V | 22 | Evaluation done right | an honest report card across every modality | 4 | 24 GB GPU |
| V | 23 | Inference, quantization and serving | a fast, small model behind a voice and image demo | 5 | 24 GB GPU |
| V | 24 | Capstone: the omni speedrun | the whole omni model, rebuilt with one command | 4 | 24 GB GPU or 8 H100 GPUs |

Appendices: A, PyTorch primer. B, math refresher. C, references. D, troubleshooting. E, hardware
and cost. F, glossary. G, fine-tuning existing open omni models.

## The four tracks

- **Laptop track:** every chapter, smoke runs only. You learn every idea without a GPU.
- **Single-GPU track:** every chapter except 10, with full runs on one 24 GB GPU. You finish with the baseline capstone.
- **Scale-up track:** everything, including Chapter 10 and the pro capstone on up to 8 H100 GPUs.
- **Practitioner fast path:** skim Chapters 00 to 05. Then read 06, 08, 11, and 13 to 24, plus
  appendix G.

## How long it takes

- Chapters 00 to 05 take about 21 hours. After them you have a text model that writes sentences.
- The whole path takes about 120 hours on the laptop track.
- Expect about 180 hours on the single-GPU track. Full runs add waiting time.
