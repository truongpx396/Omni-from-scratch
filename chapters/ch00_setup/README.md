<!-- GENERATED from main.py: edit main.py, not this file -->
# Chapter 00: Setup and how to use this curriculum

[Open in Colab](https://colab.research.google.com/github/truongpx396/Omni-from-scratch/blob/main/chapters/ch00_setup/main.ipynb) · [Open in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/truongpx396/Omni-from-scratch/blob/main/chapters/ch00_setup/main.ipynb) (free GPU notebooks)

**In one sentence:** you will set up your machine, pick a learning track, and run your first
check in under fifteen minutes.

**Everyday analogy:** think of a kitchen before you cook. You check the tools, read how the
recipes are laid out, and taste one small thing. Then every later recipe goes smoothly.

## What you will build

```mermaid
flowchart LR
    A[Install] --> B[omni doctor]
    B --> C[Pick a track]
    C --> D[First smoke run]
    D --> E[Read a chapter]
    classDef step fill:#dbe9ff,stroke:#1565c0
    classDef out fill:#ecdcff,stroke:#6a1b9a
    class A,B,C,D step
    class E out
```

Nothing to build yet. This chapter makes sure everything works, and shows you how every other
chapter is organized.

## At a glance

| | |
|---|---|
| **You will** | install the project; check your machine; choose a track; run a smoke test; learn the chapter layout and configs |
| **You need** | a computer with Python skills. No GPU needed. |
| **Your time** | about 1 hour: reading takes about 30 minutes; the rest is running the cells and doing the exercises |
| **Runs on** | a laptop CPU, or a free Colab or Kaggle notebook on a CPU runtime. The smoke run takes about 10 seconds. |
| **Full run** | none: this chapter trains nothing more. |
| **Tracks** | required for every track |

## 1. Install

The project uses **uv**, a fast tool that installs Python and every package at the exact versions
we tested. Follow the guide for your system:

- Linux: `setup/linux.md`
- macOS: `setup/macos.md`
- Windows: `setup/windows.md`
- No computer of your own, or you want a free GPU: `setup/cloud-notebooks.md`

All guides end with the same two commands, run inside the project folder:

```bash
uv sync --group dev
uv run pytest chapters/ch03_attention
```

If the tests pass, you are ready. Now check the versions from Python.

```python
import platform
import subprocess
import sys
from pathlib import Path

import torch

print("Python ", platform.python_version())
print("PyTorch", torch.__version__)
```

**Expected output** (newer patch versions are fine)

```text
Python  3.12.8
PyTorch 2.16.0
```

## 2. Check your machine

The `omni` command is installed with the project. Its `doctor` subcommand looks at your hardware
and recommends a **track**: a path through the chapters that fits your machine.

In a terminal you would type `omni doctor`. From Python, we call the same function.

```python
from omni.cli.main import main as omni

omni(["doctor"])
```

**Expected output** (on an Apple Silicon laptop; yours will differ)

```text
Python      : 3.12.8 (Darwin arm64)
PyTorch     : 2.16.0
Accelerator : MPS
RAM         : 26 GB
Free disk   : 15 GB
Recommended track: Laptop track (16 GB RAM laptop, no GPU)
```

## 3. Pick a track

| Track | Hardware | What you run |
|---|---|---|
| Laptop | 16 GB RAM, no GPU | every chapter's smoke run |
| Free cloud GPU | a T4 on Colab or Kaggle | every notebook, and the shorter full runs |
| Single-GPU | one 24 GB GPU, your own or rented | every full run, and the baseline capstone |
| Scale-up | up to one node with 8 H100 GPUs | distributed training, and the pro capstone |
| Practitioner fast path | any | only the chapters marked "required" for practitioners |

You can switch tracks at any time. Every chapter runs on a laptop first. On Apple computers,
PyTorch can use the built-in GPU through Metal Performance Shaders (MPS). The laptop track still
applies, because MPS memory is shared with the rest of the system.

Chapter code trains on a GPU with Compute Unified Device Architecture (CUDA) when there is one,
such as the free T4 on Colab, and on the CPU otherwise. To choose, set the environment variable
`OMNI_DEVICE` to `cpu`, `cuda` or `mps` before you start Python.

## 4. Your first smoke run

A **smoke run** is a tiny version of a chapter's work. It proves the code runs, in under ten
minutes on a laptop. Here we run Chapter 03's summary script, exactly as you would in a
terminal.

```python
result = subprocess.run([sys.executable, "summary.py", "--config", "configs/smoke.toml"],
                        cwd="../ch03_attention", capture_output=True, text=True)
print(result.stdout)
```

**Expected output**

```text
max difference vs PyTorch: 1.2e-07
first 9 outputs unchanged: True
```

You just checked an attention layer against PyTorch's own. Chapter 03 explains every line.

## 5. How every chapter is organized

Every chapter folder has the same parts. Learn them once, and every chapter feels familiar.

```python
for path in sorted(Path("../ch03_attention").iterdir()):
    if not path.name.startswith((".", "__")):
        print(path.name + ("/" if path.is_dir() else ""))
```

**Expected output**

```text
README.md
chapter.toml
configs/
exercises/
expected/
main.ipynb
main.py
solutions/
summary.py
tests/
```

What each part is for:

- `main.py` is the single source. You read it as `main.ipynb` (a notebook) or `README.md` (a
  page). A tool writes those two files and `summary.py` from `main.py`, so all three agree.
- `summary.py` is the whole chapter as one script.
- `configs/` holds the settings for the smoke run and the full run.
- `exercises/` and `solutions/` hold practice tasks with automatic checks.
- `tests/` proves the chapter's code is correct.
- `expected/` holds the outputs you should see.
- `chapter.toml` lists the goals, the time needed and the tracks.

Inside a chapter, every idea goes the same way: plain words, a tiny example you can check by
hand, minimal code, a test, then a faster version with a measurement.

## 6. Configs and overrides

Every run reads its settings from a small **config** file. It uses Tom's Obvious, Minimal
Language (TOML), which is easy to read and to edit. Here is Chapter 03's smoke config.

```python
print(Path("../ch03_attention/configs/smoke.toml").read_text(encoding="utf-8"))
```

You can change any value from the command line without editing the file. Write it as
`section.key=value`, for example `python summary.py model.d_model=64`. In Python, pass the same
text to `load_config`. A typo is an error with a hint, so mistakes never pass silently.

```python
from omni.core.config import load_config
from omni.core.errors import ConfigError

cfg = load_config("../ch03_attention/configs/smoke.toml", ["model.d_model=64"])
print("model.d_model =", cfg.model.d_model)
try:
    load_config("../ch03_attention/configs/smoke.toml", ["model.d_modle=64"])
except ConfigError as err:
    print("error:", str(err).split(": ", 1)[1])
```

**Expected output**

```text
model.d_model = 64
error: unknown key `model.d_modle` (did you mean `d_model`?)
```

## 7. Where to get help

- Every chapter ends with a pitfalls table: symptom, cause and fix. Start there.
- `docs/troubleshooting.md` covers exploding losses, memory errors, Macs and Windows.
- `docs/glossary.md` explains every term in plain words.
- Still stuck? Ask in the project's GitHub Discussions. Include the output of `omni doctor`.

## 8. The whole chapter in one command

The function below runs the machine check and prints your recommended track. It goes into
`summary.py`, so `python summary.py --config configs/smoke.toml` does the same thing.

```python
def main(argv=None):
    """Check the machine with `omni doctor`; print the recommended track."""
    import argparse

    from omni.cli.main import main as omni
    from omni.core.config import load_config

    parser = argparse.ArgumentParser(description="Chapter 00: setup")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    load_config(args.config, args.overrides)  # proves the config system works
    return omni(["doctor"])
```

Run it here with the smoke config.

```python
main(["--config", "configs/smoke.toml"])
```

**Expected output**: the same report as in section 2.

## Good practices and common pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| `omni: command not found` | The project environment is not active | Prefix commands with `uv run`, for example `uv run omni doctor` |
| Import errors such as `No module named torch` | Packages not installed | Run `uv sync --group dev` in the project folder |
| `config file not found` | Running from the wrong folder | Run chapter scripts from the chapter folder, or give the full path |
| Notebook cells cannot find files | The notebook started in another folder | Open the notebook from its chapter folder |

## Scale-up path

- **When smoke runs feel easy:** try a full run. The shorter ones fit a free T4 on Colab or
  Kaggle, about 6 times slower than a 24 GB GPU; for the rest, rent one 24 GB GPU.
  Each chapter's "At a glance" gives both times, and `docs/hardware-and-cost.md` compares prices.
- **For the pro capstone:** rent a node with 8 H100 GPUs for a day. The same code runs there.
- **Without a computer:** free cloud notebooks run every smoke run (`setup/cloud-notebooks.md`).

## Recap

- Install with uv, then run the pilot chapter's tests to confirm everything works.
- `omni doctor` checks your machine and recommends a track.
- Every chapter runs on a laptop first and shows how to scale up.
- Each chapter has one source, `main.py`, plus configs, exercises, tests and expected outputs.
- Configs are small files, and any value can be changed from the command line.

## Exercises

[Open the exercises in Colab](https://colab.research.google.com/github/truongpx396/Omni-from-scratch/blob/main/chapters/ch00_setup/exercises/exercises.ipynb) · [Open them in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/truongpx396/Omni-from-scratch/blob/main/chapters/ch00_setup/exercises/exercises.ipynb)

Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.

1. **Warm-up:** run the doctor and record which track it recommends.
2. **Core:** override a config value from the command line.

## Further reading

- [Learner roadmap](../../docs/roadmap.md): the whole path on one page.
- [How to use this curriculum](../../docs/how-to-use.md): tracks, chapter layout and help.
- [Hardware and cost](../../docs/hardware-and-cost.md): what each track needs.

## Feedback

How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
your time, and how often you re-read. Name the chapter in the form; your answers shape the
next release.

[feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
