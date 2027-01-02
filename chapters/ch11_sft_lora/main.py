# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 11: Instruction tuning and LoRA
#
# **In one sentence:** you will turn a model that only continues text into an assistant that
# follows instructions, first by training all of its weights, then by training a tiny add-on.
#
# **Everyday analogy:** a well-read new employee knows a lot but not how your team works. A week
# of worked examples teaches them the format; they do not need to go back to school.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Base model, Chapter 06] --> B[Chat template]
#     B --> C[Loss on replies only]
#     C --> D[Supervised fine-tuning]
#     C --> E[LoRA adapter]
#     D --> F[Instruction-following score]
#     E --> F
#     classDef data fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class B,C data
#     class A,D,E model
#     class F out
# ```
#
# A pretrained model has read a lot of text, but it only knows one job: write what comes next. Ask
# it a question and it may write another question. **Supervised fine-tuning (SFT)** shows it
# thousands of conversations, so it learns to answer. **LoRA** (low-rank adaptation) does the same
# job by training a small add-on and leaving the original weights untouched.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | write a chat template, mask the loss to replies, fine-tune a base model, build LoRA from scratch, and score instruction following |
# | **You need** | Chapter 06 (the modern model) and Chapter 05 (the training loop) |
# | **Reading time** | about 75 minutes |
# | **Compute** | about 3 minutes on a laptop CPU. Full run: about 4 hours on one 24 GB GPU. |
# | **Tracks** | required for every track |

# %% [markdown]
# ## Setup
#
# We start from Chapter 06's small modern model, trained on web text. We load the one that
# Chapter 06 saved, or train it now if it is missing (about 2 minutes).

# %%
import os
import random
import time

import torch

from omni.core.checkpoint import find_checkpoint
from omni.core.config import load_config
from omni.core.logging import make_run_dir
from omni.train.stages import pretrain_modern

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
BASE = "runs/ch06-smoke/checkpoints/last"  # relative to the repository root
if not find_checkpoint(f"../../{BASE}"):
    base_cfg = load_config("../ch06_modern_arch/configs/smoke.toml", ["run.out_dir=../../runs"])
    if SMOKE:  # a quick, weak base model, saved apart from the real one
        base_cfg.train.max_steps = base_cfg.eval.every_steps = 20
        base_cfg.run.name, BASE = "ch06-quick", "runs/ch06-quick/checkpoints/last"
    pretrain_modern.run(base_cfg)
print(f"base model: {BASE}")

# %% [markdown]
# ## 1. Chat templates
#
# A conversation is a list of messages, each with a **role** (system, user or assistant) and some
# content. The model reads one stream of tokens, so we flatten the list with a fixed **chat
# template**. Ours uses two special tokens that Chapter 02's tokenizer already reserves:
#
# ```text
# <|im_start|>user
# Say cat two times.<|im_end|>
# <|im_start|>assistant
# cat cat<|im_end|>
# ```
#
# Content can also hold media: a part such as `{"type": "image"}` becomes the `<|image|>`
# placeholder, which Chapters 13 to 15 replace with encoder vectors. `parse` undoes `render`
# exactly, so we can test the template. This becomes `omni/train/chat_template.py`.

# %% tags=["export=omni/train/chat_template.py"]
import re

MEDIA = ("image", "audio", "video")
IGNORE = -100  # label value that cross-entropy skips


def content_text(content):
    """A message's content as text; media parts become placeholders such as <|image|>."""
    if isinstance(content, str):
        return content
    return "".join(p["text"] if p["type"] == "text" else f"<|{p['type']}|>" for p in content)


def render(messages, add_generation_prompt=False):
    """Messages -> one string; with add_generation_prompt, end with an open assistant turn."""
    text = "".join(f"<|im_start|>{m['role']}\n{content_text(m['content'])}<|im_end|>\n"
                   for m in messages)
    return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def split_content(text):
    """Text with placeholders -> plain text, or a list of text and media parts."""
    pieces = re.split(r"<\|(" + "|".join(MEDIA) + r")\|>", text)
    if len(pieces) == 1:
        return text
    parts = []
    for i, piece in enumerate(pieces):
        if i % 2:
            parts.append({"type": piece})
        elif piece:
            parts.append({"type": "text", "text": piece})
    return parts


def parse(text):
    """The inverse of render: a rendered string -> the list of messages."""
    turns = re.findall(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>\n", text, flags=re.S)
    return [{"role": role, "content": split_content(body)} for role, body in turns]

# %% [markdown]
# Render a conversation with a picture in it, and parse it back.

# %%
from omni.train.chat_template import parse, render

chat = [{"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is it?"}]},
        {"role": "assistant", "content": "A cat."}]
print(render(chat))
print("round trip exact:", parse(render(chat)) == chat)

# %% [markdown]
# ## 2. Learn from the replies only
#
# In pretraining, every token is a target. In a conversation, the user's words are given: the
# model should not learn to write them. So we keep the user's tokens as input but set their
# **labels** to −100, which cross-entropy skips. Only the assistant's replies, and the
# `<|im_end|>` that closes each one, are learned. That `<|im_end|>` matters: it teaches the model
# when to stop.
#
# We encode message by message, so we always know which tokens belong to whom. Labels line up with
# the tokens here; the batches shift them by one later, so each position predicts the next token.
# The prompt for generation is built the same way, so training and use see the same tokens.

# %% tags=["export=omni/train/chat_template.py"]


def encode_chat(tok, messages, add_generation_prompt=False):
    """(token ids, labels): labels copy each assistant reply and its <|im_end|>, else IGNORE."""
    ids, labels = [], []
    for m in messages:
        head = tok.encode(f"<|im_start|>{m['role']}\n")
        body = tok.encode(content_text(m["content"]) + "<|im_end|>")
        tail = tok.encode("\n")
        learn = body if m["role"] == "assistant" else [IGNORE] * len(body)
        ids += head + body + tail
        labels += [IGNORE] * len(head) + learn + [IGNORE] * len(tail)
    if add_generation_prompt:
        head = tok.encode("<|im_start|>assistant\n")
        ids, labels = ids + head, labels + [IGNORE] * len(head)
    return ids, labels

# %% [markdown]
# Here is what the model sees, with learned tokens in brackets.

# %%
from omni.tokenizers.bpe import BPETokenizer
from omni.train.chat_template import encode_chat

tok = BPETokenizer.load(f"../../{BASE}/tokenizer.json")
example = [{"role": "user", "content": "Say cat two times."},
           {"role": "assistant", "content": "cat cat"}]
ids, labels = encode_chat(tok, example)
shown = [f"[{tok.decode([i])}]" if lab != -100 else tok.decode([i])
         for i, lab in zip(ids, labels, strict=True)]
print("".join(shown))
print(f"{sum(lab != -100 for lab in labels)} of {len(ids)} tokens are learned")

# %% [markdown]
# ## 3. Instructions you can check
#
# To see whether fine-tuning works, we need instructions whose answers a program can check.
# IFEval, a well-known benchmark, does this with rules such as "answer in capital letters". Our
# mini version has six kinds of instruction over a list of 20 everyday words:
#
# | Kind | Instruction | Reply |
# |---|---|---|
# | capitals | Write the word cat in capital letters. | CAT |
# | repeat | Say cat three times. | cat cat cat |
# | reverse | Reverse these words: cat dog sun | sun dog cat |
# | quotes | Put the word cat in quotes. | "cat" |
# | first | What is the first word of: cat dog sun? | cat |
# | last | What is the last word of: cat dog sun? | sun |
#
# The checker tests the rule, not a stored string. Each task module exposes the same three
# functions, so training data and evaluation come from one place: `make_dialogue`, `eval_items`
# and `score`. Chapter 12 adds a second task with the same shape. This becomes
# `omni/eval/tasks/ifeval_mini.py`.

# %% tags=["export=omni/eval/tasks/ifeval_mini.py"]
import random

WORDS = ["cat", "dog", "sun", "tree", "book", "fish", "bird", "milk", "rain", "door", "ship",
         "road", "star", "moon", "cake", "shoe", "hat", "lamp", "king", "rock"]
NUMBERS = {2: "two", 3: "three", 4: "four"}
KINDS = ("capitals", "repeat", "reverse", "quotes", "first", "last")
SYSTEM = "Follow the instruction exactly."


def make_item(rng, kind=None):
    """One instruction: {"kind", "prompt", "answer", "words", "n"}."""
    kind = kind or rng.choice(KINDS)
    words, n = rng.sample(WORDS, 3), rng.choice(list(NUMBERS))
    w, listed = words[0], " ".join(words)
    prompt = {"capitals": f"Write the word {w} in capital letters.",
              "repeat": f"Say {w} {NUMBERS[n]} times.",
              "reverse": f"Reverse these words: {listed}",
              "quotes": f"Put the word {w} in quotes.",
              "first": f"What is the first word of: {listed}?",
              "last": f"What is the last word of: {listed}?"}[kind]
    answer = {"capitals": w.upper(), "repeat": " ".join([w] * n), "reverse": " ".join(words[::-1]),
              "quotes": f'"{w}"', "first": words[0], "last": words[-1]}[kind]
    return {"kind": kind, "prompt": prompt, "answer": answer, "words": words, "n": n}


def score(response, item):
    """1.0 if the response follows the instruction, else 0.0 (a rule check, as in IFEval)."""
    r, words = response.strip(), item["words"]
    ok = {"capitals": lambda: r.isupper() and r == words[0].upper(),
          "repeat": lambda: r.split() == [words[0]] * item["n"],
          "reverse": lambda: r.split() == words[::-1],
          "quotes": lambda: r == f'"{words[0]}"',
          "first": lambda: r == words[0],
          "last": lambda: r == words[-1]}[item["kind"]]()
    return float(ok)

# %% [markdown]
# Training dialogues mix things up: some have a system message, some have two turns. Evaluation
# items come from a fixed seed that training never uses.

# %% tags=["export=omni/eval/tasks/ifeval_mini.py"]


def make_dialogue(rng):
    """A training conversation: one or two instructions, sometimes after a system message."""
    messages = [{"role": "system", "content": SYSTEM}] if rng.random() < 0.3 else []
    for _ in range(2 if rng.random() < 0.2 else 1):
        item = make_item(rng)
        messages += [{"role": "user", "content": item["prompt"]},
                     {"role": "assistant", "content": item["answer"]}]
    return messages


def eval_items(n=60, seed=999):
    """n held-out instructions, the same every time."""
    rng = random.Random(seed)
    return [make_item(rng, KINDS[i % len(KINDS)]) for i in range(n)]

# %% [markdown]
# The checker follows the rule: a reply in the wrong case or with an extra word fails.

# %%
from omni.eval.tasks import ifeval_mini

item = ifeval_mini.make_item(random.Random(1), "repeat")
print(item["prompt"], "->", item["answer"])
for reply in [item["answer"], item["answer"].upper(), item["answer"] + " please"]:
    print(f"  {reply!r}: {ifeval_mini.score(reply, item)}")

# %% [markdown]
# ## 4. What the base model does with an instruction
#
# We need three helpers. `load_base` loads the model that `train.init_from` names, with its
# tokenizer. `reply` writes the model's greedy reply and stops at `<|im_end|>`, reading each token
# once thanks to Chapter 06's key-value cache. `task_score` asks every held-out item of a task
# and averages the checker's verdicts. They start `omni/train/sft.py`.

# %% tags=["export=omni/train/sft.py"]
import importlib
import json
import random

import torch

from omni.core.checkpoint import load_checkpoint
from omni.core.config import load_config
from omni.core.device import DEVICE
from omni.core.errors import ConfigError
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.tokenizers.bpe import BPETokenizer
from omni.train.chat_template import IGNORE, encode_chat
from omni.train.loop import train


def base_folder(cfg):
    """The checkpoint folder that train.init_from names: 'artifact:<id>' or a local path."""
    spec = cfg.train.init_from
    if not spec:
        raise ConfigError("train.init_from must name a base model checkpoint folder")
    if spec.startswith("artifact:"):
        from omni.core.artifacts import fetch
        return fetch(spec.removeprefix("artifact:"))
    folder = cfg.resolve(spec)
    if not (folder / "model.safetensors").exists():
        raise ConfigError(f"{folder} has no model.safetensors: train or fetch the base model first")
    return folder

# %% [markdown]
# `load_base` reads the base model's saved config, builds the same model, and loads its weights.

# %% tags=["export=omni/train/sft.py"]


def load_base(cfg, device=DEVICE):
    """(model, tokenizer) from train.init_from; cfg.model takes on the base model's shape."""
    folder = base_folder(cfg)
    base_cfg = load_config(folder / "config.resolved.toml")
    if base_cfg.model.arch != "gpt_modern":
        raise ConfigError(f"{folder}: post-training needs Chapter 06's model (gpt_modern)")
    cfg.model = base_cfg.model  # the saved config then describes the fine-tuned model too
    if base_cfg.model.pos == "learned":  # one learned vector per position: the length is fixed
        cfg.data.seq_len = base_cfg.data.seq_len
    model = ModernGPT(ModernConfig.from_config(base_cfg))
    load_checkpoint(folder, model, restore_rng=False)
    return model.to(device), BPETokenizer.load(folder / "tokenizer.json")

# %% [markdown]
# `reply` builds the prompt with `encode_chat`, then picks the most likely token until the stop
# token. `task_score` finds a task module by name, so later tasks plug in without changes here.

# %% tags=["export=omni/train/sft.py"]


@torch.no_grad()
def reply(model, tok, messages, max_new_tokens=24):
    """The model's greedy reply to a conversation; it stops at <|im_end|>."""
    was_training, device = model.training, next(model.parameters()).device
    model.eval()
    ids = encode_chat(tok, messages, add_generation_prompt=True)[0]
    cache, out, stop = model.new_cache(), [], tok.special["<|im_end|>"]
    logits, _ = model(torch.tensor([ids], device=device), cache=cache)
    for _ in range(max_new_tokens):
        token = int(logits[0, -1].argmax())
        if token == stop:
            break
        out.append(token)
        logits, _ = model(torch.tensor([[token]], device=device), cache=cache)
    model.train(was_training)
    return tok.decode(out)


def load_task(name):
    """A task module from omni/eval/tasks/ by name, such as 'ifeval-mini'."""
    return importlib.import_module(f"omni.eval.tasks.{name.replace('-', '_')}")


def task_score(model, tok, name, n=60):
    """(mean score, score by kind) of the model's replies to a task's held-out items."""
    task, by_kind = load_task(name), {}
    for item in task.eval_items(n):
        answer = reply(model, tok, [{"role": "user", "content": item["prompt"]}])
        by_kind.setdefault(item.get("kind", "all"), []).append(task.score(answer, item))
    scores = [s for kind in by_kind.values() for s in kind]
    return sum(scores) / len(scores), {k: sum(v) / len(v) for k, v in by_kind.items()}

# %% [markdown]
# Ask the base model. It has never seen a chat template, so it does not stop, and it does not
# answer.

# %%
from omni.train.sft import load_base, reply, task_score

cfg = load_config("configs/smoke.toml", ["run.out_dir=../../runs", f"train.init_from={BASE}"])
base, tok = load_base(cfg)
question = [{"role": "user", "content": "Say cat two times."}]
print(f"base model: {reply(base, tok, question)!r}")
base_score, _ = task_score(base, tok, "ifeval-mini")
print(f"instruction-following score of the base model: {base_score:.0%}")

# %% [markdown]
# ## 5. Supervised fine-tuning
#
# Fine-tuning is the same training loop as pretraining (Chapter 05), with three changes:
#
# 1. **Data:** conversations, rendered with the template.
# 2. **Labels:** −100 everywhere except the replies.
# 3. **Learning rate:** a little lower, and we start from the base model's weights.
#
# `ChatData` makes the batches. It draws conversations from a task generator (`task:ifeval-mini`)
# or from a `.jsonl` file of conversations, one per line. Each batch is padded to its longest
# conversation; padding has label −100, so it costs compute but no accuracy.

# %% tags=["export=omni/train/sft.py"]


def load_dialogues(path):
    """Conversations from a .jsonl file: one {"messages": [...]} object per line."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["messages"] for line in f if line.strip()]


class ChatData:
    """Conversations -> padded (ids, labels) batches, from 'task:<name>' or a .jsonl file."""

    def __init__(self, tok, source, val_fraction=0.05, seed=0):
        self.tok, self.pad = tok, tok.special["<|pad|>"]
        rngs = {"train": random.Random(seed), "val": random.Random(seed + 10**6)}
        if str(source).startswith("task:"):
            make = load_task(str(source).removeprefix("task:")).make_dialogue
            self.draw = lambda split: make(rngs[split])
        else:
            chats = load_dialogues(source)
            n_val = max(1, int(len(chats) * val_fraction))
            pools = {"val": chats[:n_val], "train": chats[n_val:]}
            self.draw = lambda split: rngs[split].choice(pools[split])

    def get_batch(self, split, batch_size, seq_len, device=DEVICE):
        """(ids, labels), each (B, T), with T the longest conversation (at most seq_len)."""
        rows = []
        for _ in range(batch_size):
            ids, labels = encode_chat(self.tok, self.draw(split))
            rows.append((ids[:-1][:seq_len], labels[1:][:seq_len]))  # predict the next token
        width = max(len(x) for x, _ in rows)
        x = torch.full((batch_size, width), self.pad)
        y = torch.full((batch_size, width), IGNORE)
        for i, (ids, labels) in enumerate(rows):
            x[i, :len(ids)], y[i, :len(labels)] = torch.tensor(ids), torch.tensor(labels)
        return x.to(device), y.to(device)

# %% [markdown]
# The repository bundles 200 such conversations in a file. Load them and look at one batch: each
# row is a conversation, padded on the right.

# %%
from omni.train.sft import ChatData, load_dialogues

sample = "../../data/samples/text/sft_sample.jsonl"
print(f"{len(load_dialogues(sample))} conversations; the first: {load_dialogues(sample)[0]}")
x, y = ChatData(tok, sample).get_batch("train", 4, 128)
print(f"batch of ids {tuple(x.shape)}; learned tokens per row: {(y != -100).sum(dim=1).tolist()}")

# %% [markdown]
# `train_sft` ties it together: load the base model, make the data, and run Chapter 05's loop. It
# saves the tokenizer next to the checkpoint, so `omni chat` can load it.

# %% tags=["export=omni/train/sft.py"]


def chat_data(cfg, tok):
    """ChatData for data.path: 'task:<name>', or a .jsonl file relative to the repository."""
    source = cfg.data.path or "task:ifeval-mini"
    source = source if source.startswith("task:") else cfg.resolve(source)
    return ChatData(tok, source, cfg.data.val_fraction, cfg.run.seed)


def train_sft(cfg, model=None, tok=None, resume=None, hooks=None, device=DEVICE):
    """Fine-tune train.init_from (or the given model) on conversations; returns 4 things."""
    seed_everything(cfg.run.seed)
    if model is None:
        model, tok = load_base(cfg, device)
    data, run_dir = chat_data(cfg, tok), make_run_dir(cfg)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    tok.save(run_dir / "checkpoints" / "last" / "tokenizer.json")
    return model, tok, data, summary

# %% [markdown]
# Fine-tune the base model for a few hundred steps, then ask again.

# %%
from omni.train.sft import train_sft

if SMOKE:  # a quick run saves apart from the real one, which Chapter 12 starts from
    cfg.train.max_steps, cfg.eval.every_steps, cfg.run.name = 10, 10, "ch11-quick"
start = time.perf_counter()
sft_model, tok, data, result = train_sft(cfg)
print(f"fine-tuned in {time.perf_counter() - start:.0f} s")
print(f"fine-tuned model: {reply(sft_model, tok, question)!r}")
sft_score, by_kind = task_score(sft_model, tok, "ifeval-mini")
print(f"instruction-following score: base {base_score:.0%} -> fine-tuned {sft_score:.0%}")
print("by kind:", {k: f"{v:.0%}" for k, v in by_kind.items()})

# %% [markdown]
# ## 6. LoRA: train a small add-on instead
#
# Full fine-tuning updates every weight, so it needs memory for every weight's gradient and
# optimizer state, and it saves a whole new model. **LoRA** keeps the weight matrix $W$ frozen and
# learns a low-rank change next to it:
#
# $$y = W x + \frac{\alpha}{r} B A x$$
#
# Here $A$ is $r \times d_{in}$ and $B$ is $d_{out} \times r$, with a small rank $r$ such as 8.
# $B$ starts at zero, so at first the model is exactly the base model. After training, we can
# *merge* the change into $W$, and the model runs as fast as before. *Unmerge* subtracts it
# again, so one base model can switch between adapters.

# %% tags=["export=omni/train/lora.py"]
import copy

import torch
import torch.nn as nn

from omni.core.checkpoint import save_checkpoint
from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.train.loop import train
from omni.train.sft import chat_data, load_base

TARGETS = {"attention": ("q", "k", "v", "out"),
           "all-linear": ("q", "k", "v", "out", "gate", "up", "down")}


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank change (alpha / r) * B @ A."""

    def __init__(self, base, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base, self.scale, self.merged = base, alpha / r, False
        like = {"device": base.weight.device, "dtype": base.weight.dtype}  # where the base layer is
        self.A = nn.Parameter(torch.randn(r, base.in_features, **like) / base.in_features**0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, **like))
        self.drop = nn.Dropout(dropout)
        base.weight.requires_grad_(False)

    def delta(self):
        """The change this adapter adds to the weight matrix."""
        return self.scale * self.B @ self.A

    def forward(self, x):
        """Base output plus the low-rank path (skipped once merged into the weight)."""
        y = self.base(x)
        return y if self.merged else y + self.scale * (self.drop(x) @ self.A.T) @ self.B.T

# %% [markdown]
# Merging adds `delta()` to the frozen weight; unmerging subtracts it. `add_lora` freezes the whole
# model, then wraps every linear layer whose name is in the target list.

# %% tags=["export=omni/train/lora.py"]


@torch.no_grad()
def merge(self):
    """Add the change into the base weight; the low-rank path is then skipped."""
    if not self.merged:
        self.base.weight += self.delta()
        self.merged = True


@torch.no_grad()
def unmerge(self):
    """Take the change back out of the base weight."""
    if self.merged:
        self.base.weight -= self.delta()
        self.merged = False


LoRALinear.merge, LoRALinear.unmerge = merge, unmerge

# %% [markdown]
# `add_lora` walks the model's layers and swaps each target `nn.Linear` for a wrapped one.
# `count_trainable` shows how small the adapter is.

# %% tags=["export=omni/train/lora.py"]


def add_lora(model, r=8, alpha=16, targets="attention", dropout=0.0):
    """Freeze model, then wrap its target linear layers in LoRALinear; returns their names."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = []
    for parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and name in TARGETS[targets]:
                setattr(parent, name, LoRALinear(child, r, alpha, dropout))
                wrapped.append(f"{parent_name}.{name}")
    return wrapped


def adapters(model):
    """Every LoRALinear in the model."""
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def count_trainable(model):
    """(trainable parameters, all parameters); tied weights count once."""
    params = list(model.parameters())
    return sum(p.numel() for p in params if p.requires_grad), sum(p.numel() for p in params)

# %% [markdown]
# Check the two promises: a fresh adapter changes nothing, and merging gives the same outputs as
# the separate path.

# %%
from omni.train.lora import adapters, add_lora, count_trainable

lora_model, _ = load_base(cfg)
ids = torch.tensor([encode_chat(tok, question, add_generation_prompt=True)[0]], device=DEVICE)
before = lora_model(ids)[0]
names = add_lora(lora_model, r=8, alpha=16, targets="attention")
print(f"wrapped {len(names)} layers, e.g. {names[0]}")
print("fresh adapter changes nothing:", torch.equal(lora_model(ids)[0], before))
for layer in adapters(lora_model):
    torch.nn.init.normal_(layer.B, std=0.02)  # pretend it was trained
separate = lora_model(ids)[0]
for layer in adapters(lora_model):
    layer.merge()
merged = lora_model(ids)[0]
print("merged equals separate:", torch.allclose(merged, separate, atol=1e-4, rtol=1e-4))
trainable, total = count_trainable(lora_model)
print(f"trainable: {trainable:,} of {total:,} parameters ({trainable / total:.1%})")

# %% [markdown]
# ### Why a low rank is enough, and when it is not
#
# Any change to a $d \times d$ matrix can be written as $B A$ with rank $r = d$. A smaller $r$
# keeps only the change's $r$ strongest directions. `fit_delta` makes this concrete: it sets $A$
# and $B$ from the singular value decomposition of a wanted change. Fine-tuning changes turn out
# to be close to low rank, which is why LoRA works with $r$ far below $d$.

# %% tags=["export=omni/train/lora.py"]


@torch.no_grad()
def fit_delta(layer, delta):
    """Set A and B so that delta() is the best rank-r approximation of `delta`."""
    u, s, vh = torch.linalg.svd(delta / layer.scale, full_matrices=False)
    r, root = layer.A.shape[0], s[:layer.A.shape[0]].sqrt()
    layer.B.copy_(u[:, :r] * root)
    layer.A.copy_(root[:, None] * vh[:r])

# %% [markdown]
# Try it on a random change to a 64 × 64 matrix, and on a change that is truly rank 4.

# %%
from omni.train.lora import LoRALinear, fit_delta

torch.manual_seed(0)
for kind, wanted in [("random", torch.randn(64, 64)),
                     ("rank 4", torch.randn(64, 4) @ torch.randn(4, 64))]:
    errors = []
    for r in (1, 4, 16, 64):
        layer = LoRALinear(torch.nn.Linear(64, 64, bias=False), r=r, alpha=r)
        fit_delta(layer, wanted)
        errors.append(f"r={r}: {(layer.delta() - wanted).norm() / wanted.norm():.2f}")
    print(f"{kind:>6} change, relative error  " + "  ".join(errors))

# %% [markdown]
# ### Training with LoRA
#
# `train_lora` is `train_sft` with an adapter: load the base model, wrap its layers, and train.
# The optimizer only gets gradients for $A$ and $B$. At the end we merge the adapter and save the
# merged model separately in `checkpoints/merged`, a plain model that `omni chat` can load;
# `checkpoints/last` keeps the adapter, so a stopped run can resume.

# %% tags=["export=omni/train/lora.py"]


def strip_adapters(model):
    """Merge every adapter and put the plain nn.Linear back: a normal model again."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                child.merge()
                child.base.weight.requires_grad_(True)
                setattr(parent, name, child.base)
    return model


def train_lora(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a LoRA adapter on train.init_from; returns (model, tokenizer, data, summary)."""
    seed_everything(cfg.run.seed)
    model, tok = load_base(cfg, device)
    add_lora(model, cfg.lora.r, cfg.lora.alpha, cfg.lora.targets, cfg.lora.dropout)
    data, run_dir = chat_data(cfg, tok), make_run_dir(cfg)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    tok.save(run_dir / "checkpoints" / "last" / "tokenizer.json")
    merged = run_dir / "checkpoints" / "merged"
    save_checkpoint(merged, strip_adapters(copy.deepcopy(model)), config=cfg)
    tok.save(merged / "tokenizer.json")
    return model, tok, data, summary

# %% [markdown]
# Train two adapters for the same number of steps as the full fine-tune: one on the attention
# layers only, one on every linear layer. LoRA wants a much higher learning rate than full
# fine-tuning, because its updates start from zero: 0.02 here, against 0.001.

# %%
from omni.train.lora import train_lora

lora_scores = {}
for targets in ("attention", "all-linear"):
    lora_cfg = load_config("configs/lora_smoke.toml",
                           ["run.out_dir=../../runs", f"train.init_from={BASE}",
                            f"lora.targets={targets}", f"run.name=ch11-lora-{targets}"])
    if SMOKE:
        lora_cfg.train.max_steps = lora_cfg.eval.every_steps = 10
    model, tok, _, _ = train_lora(lora_cfg)
    trainable, total = count_trainable(model)
    lora_scores[targets] = task_score(model, tok, "ifeval-mini")[0]
    print(f"LoRA on {targets:<10}: {trainable / total:5.1%} of the weights trained, "
          f"score {lora_scores[targets]:.0%}")
print(f"full fine-tuning: 100% of the weights trained, score {sft_score:.0%}")

# %% [markdown]
# ## 7. QLoRA: a frozen model can be small
#
# The frozen base weights only need to be read, never updated. **QLoRA** stores them in 4 bits
# and turns each block back into floats just in time for the matrix product. Gradients still flow
# into the adapter in full precision. A 4-bit value holds one of 16 levels; we use 15, centered on
# zero, and one scale per block of 64 weights maps them back.
#
# Here is the idea in a few lines (Chapter 23 builds real quantized kernels).

# %%


def quantize_4bit(w, block=64):
    """Round blocks of weights to 15 levels around zero, with one scale per block."""
    flat = w.reshape(-1, block)
    scale = flat.abs().amax(dim=1, keepdim=True) / 7
    codes = torch.round(flat / scale).clamp(-7, 7)  # integers -7..7: fit in 4 bits
    return codes, scale


w = load_base(cfg)[0].blocks[0].attn.q.weight.detach()
codes, scale = quantize_4bit(w)
error = ((codes * scale).reshape(w.shape) - w).norm() / w.norm()
full_bits, small_bits = 32 * w.numel(), 4 * w.numel() + 16 * scale.numel()
print(f"relative error {error:.3f}; memory {full_bits / small_bits:.1f}x smaller than 32-bit")

# %% [markdown]
# | Way to fine-tune | Weights in memory | Gradients and optimizer state | Saved per task |
# |---|---|---|---|
# | Full fine-tuning | all, 16 or 32 bits | for every weight | a whole model |
# | LoRA | all, 16 bits | adapter only (about 1%) | the adapter (megabytes) |
# | QLoRA | all, 4 bits | adapter only | the adapter |

# %% [markdown]
# ## 8. The stages, chatting, and the whole chapter
#
# Two stages wrap the chapter's training functions, so `omni train sft` and `omni train lora` run
# them from a config. `omni chat` notices a fine-tuned checkpoint (its stage is `sft` or `lora`)
# and wraps your prompt in the chat template:
#
# ```bash
# omni train sft --config chapters/ch11_sft_lora/configs/smoke.toml
# omni chat --ckpt runs/ch11-sft-smoke/checkpoints/last --prompt "Say moon three times."
# ```

# %% tags=["export=omni/train/stages/sft.py"]
from omni.core.device import DEVICE
from omni.train.sft import train_sft


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Fine-tune train.init_from on the conversations in data.path."""
    return train_sft(cfg, resume=resume, hooks=hooks, device=device)[3]

# %% [markdown]
# The LoRA stage is the same, with the adapter.

# %% tags=["export=omni/train/stages/lora.py"]
from omni.core.device import DEVICE
from omni.train.lora import train_lora


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a LoRA adapter on train.init_from; the merged model lands in checkpoints/merged."""
    return train_lora(cfg, resume=resume, hooks=hooks, device=device)[3]

# %% [markdown]
# The function below fine-tunes from a config and reports the instruction-following score before
# and after. It goes into `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Fine-tune a base model from a config; report the instruction-following score."""
    import argparse

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE
    from omni.train.sft import load_base, task_score, train_sft

    parser = argparse.ArgumentParser(description="Chapter 11: instruction tuning")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    base, tok = load_base(cfg, args.device)
    before = task_score(base, tok, "ifeval-mini")[0]
    model, tok, _, result = train_sft(cfg, resume=resolve_resume(args.resume, cfg),
                                     device=args.device)
    after = task_score(model, tok, "ifeval-mini")[0]
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.3f}; "
          f"instruction-following score: base {before:.0%} -> fine-tuned {after:.0%}")


# %% [markdown]
# Run it here with the smoke config and fewer steps.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs", "run.name=ch11-summary",
      f"train.init_from={BASE}", f"train.max_steps={10 if SMOKE else 300}",
      "eval.every_steps=1000"])

# %% [markdown]
# **Expected output** (300 steps; the smoke config's 600 reach 88%)
#
# ```text
# loss 8.10 -> 0.508; instruction-following score: base 0% -> fine-tuned 52%
# ```
#
# The first loss is high because the base model has never seen `<|im_start|>` or `<|im_end|>`:
# their embeddings are still random.

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | The model answers, then keeps writing a new user turn | `<|im_end|>` was not learned | Keep the closing token in the labels; stop generation on it |
# | The model repeats the question | The loss covered the user's tokens | Set labels to −100 outside the replies |
# | Good training loss, bad replies in chat | Chat uses a different template than training | Build prompts with the same function in both (`encode_chat`) |
# | LoRA barely moves | Learning rate too low for an adapter that starts at zero | Try 10 to 20 times the full fine-tuning rate; back off if the loss jumps (0.03 diverges here) |
# | The model forgets general knowledge | Too many steps on a narrow task | Fewer steps, mix in general chat data, or use LoRA |
# | Merged model differs from the adapter | Merged twice, or merged into a quantized weight | Track the merged flag; merge into a full-precision copy |

# %% [markdown]
# ## Scale-up path
#
# - **Real chat data:** fine-tune Chapter 06's full model on SmolTalk (`configs/full.toml`,
#   card `data/cards/smoltalk-en.md`); the instruction-following eval stays the same.
# - **Bigger models on one GPU:** LoRA on all linear layers with rank 16 to 64; keep the base in
#   bf16, or in 4 bits for QLoRA (appendix G covers Hugging Face's parameter-efficient
#   fine-tuning library).
# - **Packing:** join several short conversations into one sequence with document masks
#   (Chapter 07) to waste less compute on padding.

# %% [markdown]
# ## Recap
#
# - A chat template turns messages into one token stream; `parse` must undo `render` exactly.
# - Fine-tuning learns from the replies only: every other label is −100.
# - The closing `<|im_end|>` is part of each reply, so the model learns when to stop.
# - LoRA trains a low-rank change $BA$ next to frozen weights, and merges into them afterwards.
# - Measure instruction following with checks a program can run, before and after.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** render a conversation with the chat template by hand.
# 2. **Core:** count the trainable parameters of LoRA on attention only and on all linear layers.
# 3. **Stretch:** build DoRA, which splits each weight into a length and a direction.
#
# ## Further reading
#
# - [Fine-tuning and post-training](../../docs/resources.md#6-fine-tuning-and-post-training-sft-dpo-rl):
#   instruction tuning, LoRA, and the libraries that do it at scale.
# - [Fully open model recipes](../../docs/resources.md#3-fully-open-model-recipes-weights-data-code-logs):
#   how Tülu, OLMo and SmolLM post-train their models.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
