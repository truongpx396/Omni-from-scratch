<!-- GENERATED from main.py: edit main.py, not this file -->
# Appendix G: Fine-tune an open omni model (practitioner path)

[Open in Colab](https://colab.research.google.com/github/truongpx396/Omni-from-scratch/blob/main/appendix/G_practitioner_finetune_open_omni/main.ipynb) · [Open in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/truongpx396/Omni-from-scratch/blob/main/appendix/G_practitioner_finetune_open_omni/main.ipynb) (free GPU notebooks)

**In one sentence:** you will decide when to build a model and when to adapt an existing one,
then adapt one with the standard open libraries in a few dozen lines.

**Everyday analogy:** you learned to build a car engine from parts. To deliver groceries
tomorrow, you still lease a van and fit shelves in it.

## What you will build

```mermaid
flowchart LR
    A[Open model from the Hub] --> B[LoRA adapters: peft]
    C[Your spoken questions and answers] --> D[Chat-formatted data]
    B --> E[Supervised fine-tuning: trl]
    D --> E
    E --> F[Before and after accuracy]
    classDef data fill:#dbe9ff,stroke:#1565c0
    classDef model fill:#fff3bf,stroke:#f9a825
    classDef out fill:#ecdcff,stroke:#6a1b9a
    class C,D data
    class A,B,E model
    class F out
```

Every idea here was built by hand in Chapter 11: chat templates, loss masking, LoRA. Hugging Face's
`transformers` loads the model, `peft` adds the adapters, and `trl` runs the training loop. This
appendix is for the practitioner group. On your computer, install it with
`uv sync --group practitioner`. On Colab or Kaggle, the next cell installs it. It also removes
an old `torchao` if peft refuses to work with it: Kaggle ships torchao 0.10, and this appendix
does not use torchao.

```python
import importlib.util
import os
import subprocess
import sys

PRACTITIONER = ["transformers>=4.45", "peft>=0.12", "trl>=0.11"]
ON_CLOUD = "google.colab" in sys.modules or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
missing = [n for n in ("transformers", "peft", "trl") if importlib.util.find_spec(n) is None]
if missing and ON_CLOUD:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PRACTITIONER], check=True)
elif missing:
    print("Missing", ", ".join(missing), "- run: uv sync --group practitioner")


def torchao_blocks_peft():
    """True if peft rejects the installed torchao version (it would fail when adding LoRA)."""
    check = "from peft.import_utils import is_torchao_available as f; f()"
    result = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)
    return "incompatible version of torchao" in result.stderr


if ON_CLOUD and importlib.util.find_spec("torchao") and torchao_blocks_peft():
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=True)
```

## At a glance

| | |
|---|---|
| **You will** | choose between building and fine-tuning, add LoRA adapters with peft, fine-tune with trl, and measure the change |
| **You need** | Chapter 11 (fine-tuning and LoRA); the `practitioner` dependency group; internet access for the Hub |
| **Your time** | about 2 hours: reading takes about 40 minutes; the rest is running the cells and doing the exercises |
| **Runs on** | a laptop CPU, or a free Colab or Kaggle notebook on a CPU runtime. The smoke run takes about 2 minutes (with a tiny model). |
| **Full run** | Optional, and machine time: it trains while you do something else. About 2 hours on one 24 GB GPU: a rented RTX 4090 (about US$0.80), or about 3 hours on an L4 or A10G (US$2 to US$3). It does not fit a free T4: the 7-billion-parameter model needs about 22 GB. |
| **Tracks** | the practitioner fast path |

## 1. Build or fine-tune?

| Your situation | Choose | Why |
|---|---|---|
| You want to understand or research how omni models work | build (this course) | every part is yours to change and measure |
| You need a new modality, tokenizer or architecture | build, reusing parts | open models do not let you change their core |
| You need a working assistant for a task this month | fine-tune | an open model already speaks, sees and reasons |
| You have a few thousand examples of your task | fine-tune with LoRA | small data adapts a big model; it cannot train one |
| The license of the open model does not allow your use | build, or pick another model | check the license before anything else |

Fine-tuning still needs this course's skills: clean data, a held-out evaluation, loss masking, and
reading curves honestly.

## Setup

The settings live in `configs/smoke.toml`: a tiny random model from the Hub for a laptop, or a
real omni model in `configs/full.toml`. Real omni models have licenses of their own: check the
license file of the model's repository before you use it, especially for commercial work.

```python
import os
import random
import tempfile
import time
import tomllib

import torch

SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the appendix's tests set this to keep runs short
with open("configs/smoke.toml", "rb") as f:
    settings = tomllib.load(f)
torch.manual_seed(0)
print(settings["model"]["id"], "| LoRA rank", settings["lora"]["r"])
```

## 2. Your data, in the chat format

Our task is Chapter 17's spoken instructions: "opposite of up" → "down", "repeat go left" →
"go left". A real omni model hears the audio through its processor; a tiny text model reads the
transcripts. Either way, each example is a **prompt** (the user's turn) and a **completion** (the
answer). With this layout, trl learns from the completion only, the loss masking of Chapter 11.
We make 400 training examples and hold out 30 with seeds the training never uses.

```python
from omni.data.multimodal.synth_speech import instruction_pair


def examples(seeds):
    """Prompt-completion pairs of spoken instructions (their transcripts)."""
    rows = []
    for seed in seeds:
        question, answer = instruction_pair(random.Random(seed))
        rows.append({"prompt": [{"role": "user", "content": question}],
                     "completion": [{"role": "assistant", "content": answer}]})
    return rows


train_rows, test_rows = examples(range(400)), examples(range(10**7, 10**7 + 30))
print(train_rows[0])
```

## 3. Load a model and score it

`transformers` downloads the model and its tokenizer, including its chat template. Scoring is
the same as in Chapter 11: greedy answers to the held-out prompts, exact match.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(settings["model"]["id"])
model = AutoModelForCausalLM.from_pretrained(settings["model"]["id"])


@torch.no_grad()
def accuracy(model, rows):
    """Share of held-out prompts answered exactly right, greedily."""
    model.eval()
    right = 0
    for row in rows:
        ids = tok.apply_chat_template(row["prompt"], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)
        out = model.generate(**ids, max_new_tokens=8, do_sample=False)
        text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        right += text.strip() == row["completion"][0]["content"]
    return right / len(rows)


before = accuracy(model, test_rows)
print(f"before fine-tuning: {before:.0%} exact")
```

## 4. LoRA adapters with peft

`LoraConfig` says where the adapters go and how big they are: Chapter 11's `add_lora` in one
object. `target_modules="all-linear"` wraps every linear layer. Our tiny model has a 32,000-word
vocabulary and layers only 16 wide, so its output layer also needs training: `modules_to_save`
trains a full copy of it next to the adapters. Real models rarely need that.

```python
from peft import LoraConfig, get_peft_model

lora = LoraConfig(r=settings["lora"]["r"], lora_alpha=settings["lora"]["alpha"],
                  target_modules="all-linear", task_type="CAUSAL_LM",
                  modules_to_save=settings["lora"].get("modules_to_save"))
model = get_peft_model(model, lora)
model.print_trainable_parameters()
```

## 5. Fine-tune with trl

`SFTTrainer` is Chapter 11's `train_sft`: it applies the chat template, masks the prompt, batches,
and runs the loop. `SFTConfig` holds what our config files hold: steps, batch size, learning rate.

Kaggle gives a notebook two GPUs. `Trainer` would then copy the model to both with
`nn.DataParallel`, which `SFTTrainer` refuses. `one_gpu` keeps the training on the first GPU.

```python
def one_gpu(config):
    """The config, set to train on one GPU even when several are visible (Kaggle's T4 x2)."""
    if config.n_gpu > 1:  # reading n_gpu sets up the devices, once
        config._n_gpu = 1  # transformers keeps the GPU count here; there is no public setting
    return config
```

Now train, and score the exact answers again.

```python
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

t = settings["train"]
# bf16 only where the hardware has it (Ampere, compute capability 8.0, or newer). A T4 reports bf16
# support, but its matrix multiplies fail in bf16, so trl's default would crash on free Colab.
BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
config = SFTConfig(output_dir=tempfile.mkdtemp(), max_steps=20 if SMOKE else t["max_steps"],
                   per_device_train_batch_size=t["batch_size"], learning_rate=t["lr"],
                   logging_steps=t["max_steps"] // 4, save_strategy="no", report_to=[],
                   bf16=BF16, use_cpu=not torch.cuda.is_available())
start = time.perf_counter()
result = SFTTrainer(model=model, args=one_gpu(config), train_dataset=Dataset.from_list(train_rows),
                    processing_class=tok).train()
after = accuracy(model, test_rows)
print(f"trained in {time.perf_counter() - start:.0f} s; loss {result.training_loss:.2f}; "
      f"exact answers {before:.0%} -> {after:.0%}")
```

The tiny model learns the format and many words (its token accuracy reaches about 70%), but only
a few whole answers come out exactly right: a model with 16-wide layers can only learn so much.
With a real model, the same 40 lines reach far higher; the full config is in `configs/full.toml`.

## 6. Merge and save

Like Chapter 11's `strip_adapters`, `merge_and_unload` folds the adapters into the weights and
returns a plain model, ready to save and serve.

```python
merged = model.merge_and_unload()
folder = tempfile.mkdtemp()
merged.save_pretrained(folder)
tok.save_pretrained(folder)
print("saved:", sorted(os.listdir(folder))[:4])
```

## Fine-tuning a real omni model

`configs/full.toml` names Qwen2.5-Omni-7B, whose model card lists the Apache 2.0 license; read the
repository's license file before use. Three things change from the tiny run:

1. **Audio in:** load the model's processor; each prompt holds the instruction's audio file, and
   the processor turns it into the model's audio features. Fine-tune the Thinker only.
2. **Memory:** load in bf16 on one 24 GB GPU; use LoRA rank 16 on the attention and feed-forward
   layers, gradient checkpointing, and batches of 4 with gradient accumulation.
3. **Evaluation:** score held-out spoken questions with Chapter 22's harness ideas: exact match
   for short answers, and a check of the spoken output with a speech recognizer.

The run is recorded as pending in `expected/PENDING`.

The function below runs the fine-tuning from a config and reports the before and after scores.
It goes into `summary.py`.

```python
def main(argv=None):
    """Fine-tune a Hub model with LoRA on spoken-instruction transcripts; report exact match."""
    import argparse
    import random
    import tempfile
    import tomllib

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    from omni.data.multimodal.synth_speech import instruction_pair

    parser = argparse.ArgumentParser(description="Appendix G: practitioner fine-tuning")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--steps", type=int, default=None, help="override train.max_steps")
    args = parser.parse_args(argv)
    with open(args.config, "rb") as f:
        s = tomllib.load(f)
    rows = [({"prompt": [{"role": "user", "content": q}],
              "completion": [{"role": "assistant", "content": a}]})
            for q, a in (instruction_pair(random.Random(i)) for i in range(400))]
    tok = AutoTokenizer.from_pretrained(s["model"]["id"])
    model = get_peft_model(AutoModelForCausalLM.from_pretrained(s["model"]["id"]), LoraConfig(
        r=s["lora"]["r"], lora_alpha=s["lora"]["alpha"], target_modules="all-linear",
        task_type="CAUSAL_LM", modules_to_save=s["lora"].get("modules_to_save")))
    steps = args.steps or s["train"]["max_steps"]
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8  # not a T4
    config = SFTConfig(output_dir=tempfile.mkdtemp(), max_steps=steps,
                       per_device_train_batch_size=s["train"]["batch_size"],
                       learning_rate=s["train"]["lr"], save_strategy="no", report_to=[],
                       bf16=bf16, use_cpu=not torch.cuda.is_available())
    result = SFTTrainer(model=model, args=one_gpu(config), train_dataset=Dataset.from_list(rows),
                        processing_class=tok).train()
    print(f"final training loss {result.training_loss:.2f}")
```

Run it here with a few steps.

```python
main(["--steps", "10" if SMOKE else "100"])
```

## Good practices and common pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| The loss sits at the logarithm of the vocabulary size | Nothing that matters is trainable, or the learning rate is far too low | Check `print_trainable_parameters`; raise the rate; for tiny models, train the output layer |
| Good loss, wrong answers in use | Different chat template at training and inference | Always use the tokenizer's `apply_chat_template` in both |
| The model repeats the question | The prompt was in the loss | Use the prompt-completion format, or `assistant_only_loss` |
| Out of memory on a 7B model | Full precision, no checkpointing | bf16, gradient checkpointing, smaller batch with accumulation, or QLoRA |
| Licence problems later | The model's license forbids your use | Read the license file first; keep a dataset card for your data |

## Scale-up path

- **One 24 GB GPU:** `configs/full.toml` fine-tunes Qwen2.5-Omni-7B's Thinker with LoRA rank 16
  in bf16, in about 2 hours.
- **Less memory:** QLoRA keeps the frozen base in 4 bits, a quarter of its size in bf16.
- **Several GPUs:** the same script runs under `accelerate launch` with one copy per GPU; for
  models that do not fit on one GPU, use fully sharded data parallel (FSDP) from Chapter 10.

## Recap

- Build to understand or to change the architecture; fine-tune to ship a task quickly.
- `transformers` loads, `peft` adds LoRA, `trl` trains: Chapter 11's ideas in library form.
- Prompt-completion data makes the loss cover the answers only.
- Tiny random models show the mechanism; real models show the quality.
- Merge the adapters before serving, and check the license before anything else.

## Exercises

[Open the exercises in Colab](https://colab.research.google.com/github/truongpx396/Omni-from-scratch/blob/main/appendix/G_practitioner_finetune_open_omni/exercises/exercises.ipynb) · [Open them in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/truongpx396/Omni-from-scratch/blob/main/appendix/G_practitioner_finetune_open_omni/exercises/exercises.ipynb)

Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.

1. **Warm-up:** turn a question and answer into the prompt-completion format.
2. **Core:** count the parameters a LoRA configuration trains, by hand.
3. **Stretch:** split examples into train and test sets with no answer shared between them.

## Further reading

- [Fine-tuning and post-training](../../docs/resources.md#6-fine-tuning-and-post-training-sft-dpo-rl):
  peft, trl and other fine-tuning libraries.
- [Omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures): the
  open omni models you can fine-tune.

## Feedback

How clear was this appendix? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
your time, and how often you re-read. Name the appendix in the form; your answers shape the
next release.

[feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
