<!-- GENERATED from main.py: edit main.py, not this file -->
# Chapter 05: Pretraining a tiny language model

[Open in Colab](https://colab.research.google.com/github/truongpx396/Omni-from-scratch/blob/main/chapters/ch05_pretraining/main.ipynb) · [Open in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/truongpx396/Omni-from-scratch/blob/main/chapters/ch05_pretraining/main.ipynb) (free GPU notebooks)

**In one sentence:** you will train the model from Chapter 04 on real text until it writes
readable sentences.

**Everyday analogy:** think of learning a language by reading. At first every next word is a
surprise. After many books, you can guess the next word most of the time.

## What you will build

```mermaid
flowchart LR
    A[Web text] --> B[Tokenizer]
    B --> C[Token shards]
    C --> D[GPT]
    D --> E[Next-token loss]
    E --> D
    D --> F[Checkpoint]
    F --> G[Sample text]
    classDef raw fill:#d9f2d9,stroke:#2e7d32
    classDef step fill:#dbe9ff,stroke:#1565c0
    classDef stored fill:#d4f1f1,stroke:#00838f
    classDef model fill:#fff3bf,stroke:#f9a825
    classDef loss fill:#ffd6d6,stroke:#c62828
    classDef ckpt fill:#e6e6e6,stroke:#616161
    classDef out fill:#ecdcff,stroke:#6a1b9a
    class A raw
    class B step
    class C stored
    class D model
    class E loss
    class F ckpt
    class G out
```

**Pretraining** means teaching a model to predict the next token on lots of ordinary text. It is
the first and biggest stage for every large language model.

## At a glance

| | |
|---|---|
| **You will** | compute the next-token loss by hand; prepare token shards; load batches fast; schedule the learning rate; write a training loop with checkpoints; train and sample |
| **You need** | Chapter 02 (tokenizer) and Chapter 04 (GPT) |
| **Your time** | about 5 hours: reading takes about 75 minutes; the rest is running the cells and doing the exercises |
| **Runs on** | a free GPU notebook: Colab (T4 GPU) or Kaggle (GPU T4 x2). On a laptop CPU the smoke run takes about 2 minutes. |
| **Full run** | Optional, and machine time: it trains while you do something else. About 3 hours on one 24 GB GPU: a rented RTX 4090 (about US$1.20), or about 4 hours on an L4 or A10G (US$3 to US$4). On a free T4 (Colab or Kaggle): about 19 hours in fp16 with `precision.dtype=auto`, over more than one session: keep checkpoints and continue with `--resume auto`. It needs about 18 GB as configured; if a T4's 16 GB run out, halve the batch and accumulate gradients (Chapter 08). |
| **Tracks** | required for every track; the full run belongs to the Single-GPU track |

## Setup

We need PyTorch, NumPy for the token files, and the tokenizer and model from earlier chapters.

```python
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from omni.nn.gpt import GPT, GPTConfig
from omni.nn.sampling import generate
from omni.tokenizers.bpe import BPETokenizer

torch.manual_seed(0)
SAMPLE = Path("../../data/samples/text/fineweb_edu_sample.txt")
WORK = Path("../../runs/ch05-notebook")  # scratch space; git ignores runs/
WORK.mkdir(parents=True, exist_ok=True)
```

## 1. The next-token loss, by hand

At every position the model gives a probability to each possible next token. The loss looks
only at the true next token: *loss = −ln(probability of the true token)*.

Say the vocabulary is three tokens and the model says [0.7, 0.2, 0.1]. If the true token is the
first one, the loss is −ln 0.7 = 0.357. If it is the third one, the loss is −ln 0.1 = 2.303.
Confident and right is cheap. Confident and wrong is expensive.

```python
probs = torch.tensor([[0.7, 0.2, 0.1], [0.7, 0.2, 0.1]])
targets = torch.tensor([0, 2])
print("by hand:", [round(-math.log(p), 3) for p in (0.7, 0.1)])
print("PyTorch:", F.cross_entropy(probs.log(), targets, reduction="none"))
```

**Expected output**

```text
by hand: [0.357, 2.303]
PyTorch: tensor([0.3567, 2.3026])
```

`cross_entropy` takes scores (logits), so we passed log-probabilities. Training lowers the
average of this loss over every position of every text.

## 2. Token shards

Tokenizing text is slow, so we do it once and save the ids to disk. We store them as 16-bit
numbers, which is enough for any vocabulary below 65,536 tokens. We put an end-of-text token
between documents, so the model learns where texts end. A small slice goes into a separate
validation file.

This cell becomes `omni/data/prepare_text.py`.

```python
import json
from pathlib import Path

import numpy as np


def prepare_shards(text, tokenizer, out_dir, val_fraction=0.01, separator="\n<|eos|>\n"):
    """Tokenize documents into out_dir/train.bin and val.bin (uint16) plus meta.json."""
    assert tokenizer.vocab_size < 2**16, "uint16 shards need a vocabulary below 65,536"
    eos = tokenizer.special["<|eos|>"]
    ids = []
    for doc in text.split(separator):
        if doc.strip():
            ids.extend(tokenizer.encode(doc.strip()))
            ids.append(eos)
    tokens = np.array(ids, dtype=np.uint16)
    n_val = max(1, int(len(tokens) * val_fraction))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens[:-n_val].tofile(out_dir / "train.bin")
    tokens[-n_val:].tofile(out_dir / "val.bin")
    meta = {"vocab_size": tokenizer.vocab_size, "train_tokens": len(tokens) - n_val,
            "val_tokens": n_val}
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta
```

Train a 2,048-token tokenizer on the sample (Chapter 02), then prepare the shards. Five percent
goes to validation.

```python
from omni.data.prepare_text import prepare_shards

text = SAMPLE.read_text(encoding="utf-8")
tok = BPETokenizer.train(text, vocab_size=2048)
meta = prepare_shards(text, tok, WORK / "data", val_fraction=0.05)
print(meta)
n_tokens = meta["train_tokens"] + meta["val_tokens"]
print(f"{len(text.encode('utf-8')) / n_tokens:.2f} bytes per token")
```

**Expected output**

```text
{'vocab_size': 2048, 'train_tokens': 1593917, 'val_tokens': 83890}
2.98 bytes per token
```

## 3. Loading batches fast

A **memory map** lets us treat a file on disk like an array, without reading it all into memory.
That matters when the training data is hundreds of gigabytes.

A batch is several random windows of the token stream. The input `x` is a window. The target
`y` is the same window shifted by one token: each position's answer is the next token. This
cell becomes `omni/data/text.py`.

```python
import json
from pathlib import Path

import numpy as np
import torch

from omni.core.device import DEVICE


class TokenData:
    """Random training windows from train.bin / val.bin, read through a memory map."""

    def __init__(self, data_dir):
        self.dir = Path(data_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.splits = {s: np.memmap(self.dir / f"{s}.bin", dtype=np.uint16, mode="r")
                       for s in ("train", "val")}

    def get_batch(self, split, batch_size, seq_len, device=DEVICE):
        """Return x, y of shape (batch_size, seq_len); y is x shifted left by one token."""
        tokens = self.splits[split]
        starts = torch.randint(len(tokens) - seq_len - 1, (batch_size,))
        rows = [torch.from_numpy(tokens[s : s + seq_len + 1].astype(np.int64)) for s in starts]
        block = torch.stack(rows)
        return block[:, :-1].to(device), block[:, 1:].to(device)
```

Look at one tiny batch. Each row of `y` is the matching row of `x`, moved one step left.

```python
from omni.data.text import TokenData

data = TokenData(WORK / "data")
x, y = data.get_batch("train", batch_size=2, seq_len=6)
print("x:", x.tolist())
print("y:", y.tolist())
print("text of x[0]:", repr(tok.decode(x[0].tolist())))
```

**Expected output**

```text
x: [[48, 37, 436, 281, 1628, 259], [424, 1357, 282, 261, 421, 413]]
y: [[37, 436, 281, 1628, 259, 44], [1357, 282, 261, 421, 413, 267]]
text of x[0]: '0% lean protein'
```

## 4. The optimizer and the learning-rate schedule

We use **AdamW**, the standard optimizer for transformers. It adapts the step size for each
weight, and gently pulls weights toward zero, which is called **weight decay**.

The learning rate changes during training:

- **Warmup:** start small and grow for a few steps, so the first big gradients do no harm.
- **Cosine decay:** then glide down to a tenth of the peak, along half a cosine wave.
- **Warmup-stable-decay (WSD):** an alternative. Stay at the peak, then drop in the last 20% of
  the steps. You can stop and decay at any point.

By hand, with warmup 10, 110 steps and peak 1.0, cosine halfway (step 60) gives
0.1 + 0.9 · (1 + cos(π/2)) / 2 = 0.55. This cell becomes `omni/train/schedules.py`.

```python
import math


def lr_at(step, base_lr, warmup, max_steps, schedule="cosine", min_ratio=0.1, decay_frac=0.2):
    """Learning rate at `step`: linear warmup, then cosine, warmup-stable-decay, or constant."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    floor = base_lr * min_ratio
    if schedule == "constant":
        return base_lr
    if schedule == "wsd":
        decay_start = max_steps * (1 - decay_frac)
        if step < decay_start:
            return base_lr
        progress = min(1.0, (step - decay_start) / (max_steps - decay_start))
        return base_lr - (base_lr - floor) * progress
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return floor + (base_lr - floor) * 0.5 * (1 + math.cos(math.pi * progress))
```

Check the hand value, and see both schedules at a few steps.

```python
from omni.train.schedules import lr_at

for step in [0, 9, 60, 99, 110]:
    cos, wsd = lr_at(step, 1.0, 10, 110, "cosine"), lr_at(step, 1.0, 10, 110, "wsd")
    print(f"step {step:3d}: cosine {cos:.3f}   wsd {wsd:.3f}")
```

**Expected output**

```text
step   0: cosine 0.100   wsd 0.100
step   9: cosine 1.000   wsd 1.000
step  60: cosine 0.550   wsd 1.000
step  99: cosine 0.127   wsd 0.550
step 110: cosine 0.100   wsd 0.100
```

## 5. The training loop

The loop is the same recipe as Chapter 01, with four additions:

- **Gradient clipping:** if the gradients are huge, shrink them all, so one bad batch cannot
  wreck the model.
- **Gradient accumulation:** add up gradients from several small batches before one update. You
  get a big batch's effect with a small batch's memory.
- **Evaluation:** every few hundred steps, measure the loss on validation text the model never
  trains on.
- **Checkpoints:** save everything needed to resume exactly.

Later chapters speed up the loop without editing it. The loop offers **hooks**: small functions
that do nothing by default. Chapter 08 fills them with faster number formats. Chapter 10 spreads
training over many GPUs. This cell becomes `omni/train/loop.py`.

```python
import contextlib
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from omni.core.checkpoint import load_checkpoint, save_checkpoint
from omni.core.device import DEVICE
from omni.core.logging import RunLogger
from omni.train.schedules import lr_at


def identity(model):
    """Return the model unchanged (the default for wrap_model and compile_model)."""
    return model


def default_optimizer(model, cfg):
    """AdamW, with weight decay on matrices only (not on biases or norm weights)."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.optim.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.optim.lr, betas=tuple(cfg.optim.betas))


def no_step_hook(step, metrics):
    """Do nothing after a step (the default on_step)."""
```

One more default: a loss scaler that does nothing. Chapter 08 swaps in a real one for 16-bit
floating point (fp16), whose small range would turn tiny gradients into zeros. Then come the
hooks themselves.

```python
class NoScaler:
    """Loss scaling that does nothing (the default). Chapter 08's fp16 uses torch's GradScaler."""

    def scale(self, loss):
        """The loss, unchanged."""
        return loss

    def unscale_(self, optimizer):
        """Nothing to undo."""

    def step(self, optimizer):
        """A plain optimizer step."""
        optimizer.step()

    def update(self):
        """Nothing to adapt."""


@dataclass
class TrainHooks:
    """Extension points with no-op defaults; later chapters fill them in (research R3)."""

    wrap_model: Callable = identity  # Chapter 10: distributed wrappers
    build_optimizer: Callable = default_optimizer  # Chapter 08: Muon + AdamW
    autocast: Callable = field(default=contextlib.nullcontext)  # Chapter 08: bf16
    compile_model: Callable = identity  # Chapter 08: torch.compile
    on_step: Callable = no_step_hook  # anything that watches training
    scaler: object = field(default_factory=NoScaler)  # Chapter 08: fp16 loss scaling
```

Two helpers come first. One measures the validation loss. The other does a single update, with
accumulation and clipping.

```python
def batch_size(cfg):
    """Sequences per micro-batch: train.batch_size, or batch_tokens / seq_len."""
    return cfg.train.batch_size or max(1, cfg.train.batch_tokens // cfg.data.seq_len)


@torch.no_grad()
def evaluate(model, data, cfg, hooks=None, device=DEVICE):
    """Mean next-token loss over eval.iters validation batches."""
    hooks = hooks or TrainHooks()
    model.eval()
    losses = []
    for _ in range(cfg.eval.iters):
        x, y = data.get_batch("val", batch_size(cfg), cfg.data.seq_len, device)
        with hooks.autocast():
            losses.append(model(x, y)[1].item())
    model.train()
    return sum(losses) / len(losses)


def train_step(model, opt, data, cfg, hooks, device=DEVICE):
    """One optimizer update over train.grad_accum micro-batches; returns the mean loss."""
    total = 0.0
    for _ in range(cfg.train.grad_accum):
        x, y = data.get_batch("train", batch_size(cfg), cfg.data.seq_len, device)
        with hooks.autocast():
            _, loss = model(x, y)
        hooks.scaler.scale(loss / cfg.train.grad_accum).backward()
        total += loss.item() / cfg.train.grad_accum
    hooks.scaler.unscale_(opt)  # clip the real gradients, not scaled ones
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
    hooks.scaler.step(opt)  # fp16: skips the update if a gradient overflowed
    hooks.scaler.update()
    opt.zero_grad(set_to_none=True)
    return total
```

Now the loop itself. It resumes from a checkpoint if asked, logs every step, and evaluates and
saves every `eval.every_steps` steps and at the end. Long runs can also save more often with
`train.save_every`, so a stopped run loses little work.

```python
def train(model, data, cfg, hooks=None, run_dir=None, resume=None, device=DEVICE):
    """Train `model` on `data` for train.max_steps steps. Returns a summary dict."""
    hooks = hooks or TrainHooks()
    model = hooks.compile_model(hooks.wrap_model(model.to(device)))
    opt = hooks.build_optimizer(model, cfg)
    start = load_checkpoint(resume, model, opt)["step"] if resume else 0
    log = RunLogger(run_dir, cfg.log.every_steps, cfg.log.backend) if run_dir else None
    losses, metrics = [], {}
    model.train()
    try:
        for step in range(start, cfg.train.max_steps):
            lr = lr_at(step, cfg.optim.lr, cfg.optim.warmup_steps, cfg.train.max_steps,
                       cfg.optim.schedule)
            for group in opt.param_groups:
                group["lr"] = lr
            losses.append(train_step(model, opt, data, cfg, hooks, device))
            metrics = {"loss": losses[-1], "lr": lr}
            evaluate_now = (step + 1) % cfg.eval.every_steps == 0 or step + 1 == cfg.train.max_steps
            if evaluate_now:
                metrics["val_loss"] = evaluate(model, data, cfg, hooks, device)
            save_now = cfg.train.save_every and (step + 1) % cfg.train.save_every == 0
            if run_dir and (evaluate_now or save_now):
                save_checkpoint(run_dir / "checkpoints" / "last", model, opt, step=step + 1,
                                config=cfg)
            if log:
                log.log(step + 1, **metrics)
            hooks.on_step(step, metrics)
    finally:  # close the log even if training is interrupted
        if log:
            log.close()
    return {"losses": losses, "first_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None, "val_loss": metrics.get("val_loss")}
```

## 6. Train it

Here is a short run: 300 steps of 32 windows of 128 tokens, with a model of 2 blocks of width
128. First look at what the untrained model writes.

```python
from omni.core.config import load_config
from omni.train.loop import train

cfg = load_config("configs/smoke.toml")
cfg.train.max_steps = 300
torch.manual_seed(0)
model = GPT(GPTConfig.from_config(cfg))
prompt = torch.tensor([tok.encode("The sun")])
print("before:", repr(tok.decode(generate(model.eval(), prompt, 15, top_k=20)[0].tolist())))
start = time.perf_counter()
result = train(model, data, cfg, run_dir=WORK / "run")
seconds = time.perf_counter() - start
print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f}, "
      f"validation {result['val_loss']:.2f}, "
      f"{300 * cfg.train.batch_size * cfg.data.seq_len / seconds:,.0f} tokens/s")
print("after: ", repr(tok.decode(generate(model.eval(), prompt, 15, top_k=20)[0].tolist())))
```

**Expected output** (the text is random; the losses should be close)

```text
before: 'The sun dev productsidesides cal 15 bus means An Anad access goodent level'
step    100 | loss 6.196 | lr 0.004313
step    200 | loss 5.707 | lr 0.001883
step    300 | loss 5.501 | lr 0.0005002 | val_loss 5.501
loss 7.65 -> 5.50, validation 5.50, 89,131 tokens/s
after:  'The sun, and a trus and doaans the pet'
```

The loss started near ln(2048) = 7.62, a fair guess. After half a minute, the model has learned
common short words and punctuation. It still makes little sense. More data, more steps and a
bigger model fix that: see the smoke and full runs below.

## 7. Reading loss curves

Every step went into `runs/ch05-notebook/run/log.jsonl`. Plot `loss` and `val_loss` against
`step`. What you see tells you what to do next:

- **Both still falling:** train longer. This is the normal case for pretraining.
- **Training loss falls, validation loss rises:** the model memorizes its training text. Add
  more data.
- **Spikes:** the learning rate may be too high. Chapter 01's troubleshooting steps apply.

Each chapter's `expected/` folder has a **reference log**: the curve a correct run produces.
Plot yours next to it. If they part, the step where they part tells you where to look.

## 8. The pretrain stage

Everything so far fits into one stage, which `omni train pretrain` runs. It trains a tokenizer if
the config has none, prepares the shards, builds the model, and trains. It also copies the
tokenizer next to the checkpoint, so `omni chat` can load both.

Full runs take hours and may stop halfway. So the stage notes the data settings next to the
shards. A restarted run with the same settings reuses the tokenizer and shards instead of
rebuilding them. This becomes `omni/train/stages/pretrain.py`.

```python
import json
import shutil

from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.prepare_text import prepare_shards
from omni.data.text import TokenData
from omni.nn.gpt import GPT, GPTConfig
from omni.tokenizers.bpe import BPETokenizer
from omni.train.loop import train


def prepared_data(cfg, run_dir):
    """Tokenizer and token shards in run_dir: reused if built from the same settings, else built."""
    source = {"path": str(cfg.data.path), "max_bytes": cfg.data.max_bytes,
              "tokenizer": cfg.data.tokenizer, "vocab_size": cfg.model.vocab_size,
              "val_fraction": cfg.data.val_fraction}
    stamp = run_dir / "data" / "source.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) == source:
        return BPETokenizer.load(run_dir / "tokenizer.json")  # a restarted run skips this work
    raw = cfg.resolve(cfg.data.path).read_bytes()[: cfg.data.max_bytes]
    text = raw.decode("utf-8", errors="ignore")
    if cfg.data.tokenizer:
        tok = BPETokenizer.load(cfg.resolve(cfg.data.tokenizer))
    else:
        tok = BPETokenizer.train(text, vocab_size=cfg.model.vocab_size)
    tok.save(run_dir / "tokenizer.json")
    prepare_shards(text, tok, run_dir / "data", cfg.data.val_fraction)
    stamp.write_text(json.dumps(source), encoding="utf-8")  # last: only finished work counts
    return tok
```

Now the stage itself: data, model, training, and the tokenizer copied next to the checkpoint.

```python
def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Tokenizer -> token shards -> GPT -> train. Returns the training summary."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    tok = prepared_data(cfg, run_dir)
    cfg.model.vocab_size = tok.vocab_size  # a small text can yield fewer merges than asked for
    model = GPT(GPTConfig.from_config(cfg))
    summary = train(model, TokenData(run_dir / "data"), cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    print(f"checkpoint: {run_dir / 'checkpoints' / 'last'}")
    return summary
```

## 9. The whole chapter in one command

The function below runs the stage from a config file. It goes into `summary.py`. These two
commands do the same thing:

- `python summary.py --config configs/smoke.toml`
- `omni train pretrain --config chapters/ch05_pretraining/configs/smoke.toml`

Then talk to the result with `omni chat --ckpt runs/ch05-smoke/checkpoints/last`.

```python
def main(argv=None):
    """Run the pretrain stage from a config file; report how much the loss dropped."""
    import argparse

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.train.stages import pretrain

    parser = argparse.ArgumentParser(description="Chapter 05: pretraining a tiny language model")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    result = pretrain.run(cfg, resume=resolve_resume(args.resume, cfg))
    drop = 1 - result["final_loss"] / result["first_loss"]
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f} "
          f"(dropped {drop:.0%}), validation {result['val_loss']:.2f}")
```

Run it here with the smoke config. It takes under two minutes on a laptop.

```python
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs"])
```

**Expected output** (losses within about 0.1)

```text
step    100 | loss 6.114 | lr 0.004944
...
step    500 | loss 5.157 | lr 0.002867 | val_loss 5.233
...
step   1000 | loss 4.812 | lr 0.0005 | val_loss 4.906
checkpoint: ../../runs/ch05-smoke/checkpoints/last
loss 7.64 -> 4.81 (dropped 37%), validation 4.91
```

## Good practices and common pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| Loss starts far above ln(vocabulary) | Bad starting weights | Check Chapter 04's `_init_weights` and the first loss |
| Loss falls, then jumps to "nan" | Learning rate too high, or no warmup | Halve the rate; keep a warmup of a few hundred steps |
| Validation loss rises while training loss falls | Too little data: the model memorizes | Use more text, or stop earlier |
| Training is slow and the GPU sits idle | Tokenizing on the fly | Prepare token shards once, as in section 2 |
| A resumed run differs from an uninterrupted one | Random state not restored | Save and load the random states with the checkpoint |

## Scale-up path

- **At 10× the data:** stream shards from disk and never load them whole; memory maps already do
  this.
- **At 10× the speed:** use 16-bit numbers, fused kernels and compilation (Chapter 08).
- **At 100× the model:** spread the model and the batches over many GPUs (Chapter 10), and use
  scaling laws to choose the size (Chapter 09).

## Recap

- Pretraining teaches a model to predict the next token on ordinary text.
- Tokenize once into compact files, then read random windows through a memory map.
- Warm up the learning rate, then decay it with a cosine or warmup-stable-decay schedule.
- Clip gradients, evaluate on held-out text, and save checkpoints you can resume exactly.
- Hooks let later chapters speed up the loop without changing it.

## Exercises

[Open the exercises in Colab](https://colab.research.google.com/github/truongpx396/Omni-from-scratch/blob/main/chapters/ch05_pretraining/exercises/exercises.ipynb) · [Open them in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/truongpx396/Omni-from-scratch/blob/main/chapters/ch05_pretraining/exercises/exercises.ipynb)

Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.

1. **Warm-up:** change the learning rate and see what happens to the loss.
2. **Core:** show that gradient accumulation gives the same update as one big batch.
3. **Stretch:** write an early-stopping rule for a validation curve.

## Further reading

- [Courses and books](../../docs/resources.md#1-courses-books-playbooks): Chapter 5 of *Build a
  Large Language Model (From Scratch)*, and the CS336 training lectures.
- [Minimal codebases](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line):
  nanochat and modded-nanogpt, which train small language models fast.
- [Tokenizers and pretraining data](../../docs/resources.md#5-tokenizers-and-pretraining-data):
  FineWeb, FineWeb-Edu and the tools used to clean them.

## Feedback

How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
your time, and how often you re-read. Name the chapter in the form; your answers shape the
next release.

[feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
