# Setup in a free cloud notebook

No computer of your own, or you want a free GPU for a few hours? Every chapter page has
**Open in Colab** and **Open in Kaggle** links. The first code cell of each notebook fetches the
course and moves into the chapter's folder. On your own computer that cell does nothing.

Every notebook also has a menu, at the top and the bottom: the previous chapter, the exercises and
the next chapter. At the top, **All chapters** opens the full list. Each notebook you open is a new
session, so run its first code cell again. Files from the last notebook are not there, unless you
keep them in Google Drive (see [long runs](#long-runs-on-a-free-session)).

## Which service

Free tiers change often. These are the terms as of December 2026; check each site before you rely
on them.

| Service | Free GPU | Limits | Good for |
|---|---|---|---|
| **Kaggle Notebooks** | 2 × NVIDIA T4 (16 GB each) | about 30 GPU hours a week; sessions up to 12 hours | the most predictable free GPU; Chapter 10's two-GPU exercises |
| **Google Colab** | usually 1 × T4 (16 GB), when one is free | sessions up to 12 hours, about 90 minutes idle timeout; no published weekly quota | the quickest start |
| **Modal** (Starter plan) | modern GPUs such as L4, A10G and H100 | US$30 of compute a month | short runs on a GPU with fast bf16 |

Kaggle needs a phone-verified account for GPUs and Internet access. Turn both on in the notebook's
settings panel. Amazon SageMaker Studio Lab stopped taking new users in 2026.

**Pick the runtime before you run anything.** Free GPU hours are limited, and Colab counts them
for as long as a GPU runtime is connected, used or not. So use a GPU only for the notebooks that
train models:

| Runtime | Notebooks |
|---|---|
| GPU (Colab: *Runtime → Change runtime type → T4 GPU*; Kaggle: *Settings → Accelerator → GPU T4 x2*) | Chapters 05, 06, 08, 09, 11–21 and 24 |
| CPU | Chapters 00–04, 07, 10, 22 and 23, the appendices, and every exercises notebook |

Chapter code trains on the GPU when one is attached. On Colab, the Chapter 05 notebook took 740
seconds on the 2-core CPU and 38 seconds on the T4. The first cell of every notebook says which
runtime it needs, if you picked the other one. Each chapter records it as `compute.notebook` in its
`chapter.toml`.

A few chapters stay slow even on the T4, because their small models leave the GPU mostly idle while
the 2-core CPU prepares data: Chapter 18's notebook took about 10 minutes there. The numbers you get
on a GPU differ slightly from each chapter's expected outputs, which were recorded on a laptop CPU.

## What runs on a free T4

- **Every smoke run and every chapter notebook.** All of them were run on Colab's T4. The weekly
  GPU check can run them on Kaggle's T4 once its secrets are set (see below).
- **Some full runs, but slowly.** Full configs are sized for a 24 GB RTX 4090. A T4 has no fast
  bf16, but it has fast fp16: add `precision.dtype=auto` to `omni train`, and it trains in fp16
  with a loss scaler (Chapter 08). Measured on a T4 with the Chapter 05 and 06 full-size models:
  51,786 and 18,387 tokens a second, 3.5 and 2.9 times the fp32 speed. That makes a T4 about 6
  times slower than an RTX 4090, so a 3-hour full run takes about 19 hours: two or more
  sessions, continued with `--resume auto` (see below). Each chapter's **At a glance** table
  gives its free-T4 time, and the [roadmap](../docs/roadmap.md#how-long-it-takes) lists the full
  runs that fit Kaggle's weekly hours. Plan a free session with
  `omni plan --gpu t4-16gb --hours 12`.
- **Not the reference runs.** The numbers in each chapter's `expected/` folder come from the
  reference GPU in [hardware and cost](../docs/hardware-and-cost.md).

## Long runs on a free session

Free sessions stop after a few hours and delete their files. Every long job in this course can
continue where it stopped, so keep its folder somewhere that survives the session:

1. **Colab:** in the notebook's first cell, set `KEEP_RUNS_ON_DRIVE = True` and run it. Google
   asks you to allow access to your Drive. The repository's `runs/` folder then lives in
   `MyDrive/omni-runs`, so everything the notebook and `omni` commands save goes there.
   **Kaggle:** files in `/kaggle/working` are kept when you choose *Save Version*. Download the run
   folder, or attach it as a dataset next time.
2. Add `train.save_every=250` so a stopped run loses at most 250 steps.
3. In the next session, set `KEEP_RUNS_ON_DRIVE = True` again, then run the same command with
   `--resume auto`:

   ```bash
   %cd /content/Omni-from-scratch
   !omni train pretrain-modern --config chapters/ch06_modern_arch/configs/full.toml \
       train.save_every=250 --resume auto
   ```

A chapter's own training script continues the same way: `summary.py --config configs/full.toml
--resume auto` (Chapters 05, 06 and 11–21). Sweeps (`chapters/ch09_scaling/summary.py`), benchmarks
(`omni bench`) and data recipes (`omni data clean`) continue when you run the same command again.

## Running commands in a cloud notebook

The notebook's first cell is enough to read and run a chapter. To use the `omni` command too:

```bash
!pip install -q -e . --no-deps && pip install -q safetensors tomli-w jsonschema
!omni doctor
```

Run this from the repository folder, `Omni-from-scratch`. It keeps the service's own PyTorch, which
is already built for its GPU. The course runs on Python 3.11 to 3.13: Kaggle and Colab both have 3.13
(checked in January 2027), and the tests run on 3.11, 3.12 and 3.13. It
also needs PyTorch 2.4 or newer. The first cell warns you if the service has older versions.

## How the course checks this

GitHub's test machines have no GPU. So once a week, a workflow
(`.github/workflows/gpu-smoke.yml`) runs the GPU tests and every chapter's smoke tests on Kaggle's
free T4, at the latest commit. Maintainers can also run it by hand from the Actions tab.
