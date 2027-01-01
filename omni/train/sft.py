# GENERATED from chapters/ch11_sft_lora/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch11_sft_lora (see its README for the explanation)."""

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
