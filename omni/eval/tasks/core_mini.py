# GENERATED from chapters/ch22_eval/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch22_eval (see its README for the explanation)."""

import json
from pathlib import Path

import torch

MODEL_KINDS, GROUP = {"text", "chat"}, "text"
DATA = Path(__file__).resolve().parents[3] / "data" / "samples" / "text" / "core_mini.jsonl"


@torch.no_grad()
def choice_logprob(model, tok, context, choice):
    """Mean log-probability of the choice's tokens, given the context."""
    device = next(model.parameters()).device
    ctx, ans = tok.encode(context), tok.encode(" " + choice.strip())
    ids = torch.tensor([ctx + ans], device=device)
    logp = torch.log_softmax(model(ids)[0][0, :-1].float(), dim=-1)
    picked = logp[len(ctx) - 1:].gather(-1, ids[0, len(ctx):, None])
    return picked.mean().item()


def load_items(path=DATA):
    """Items {"context", "choices", "answer" (index)} from a .jsonl file."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(bundle, n=None, path=None):
    """{"core_mini": accuracy}: the most likely choice must be the right one."""
    items, right = load_items(path or DATA)[:n], 0
    for item in items:
        scores = [choice_logprob(bundle.model, bundle.tok, item["context"], c)
                  for c in item["choices"]]
        right += scores.index(max(scores)) == item["answer"]
    return {"core_mini": right / len(items)}
