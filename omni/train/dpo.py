# GENERATED from chapters/ch12_pref_rl/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch12_pref_rl (see its README for the explanation)."""

import copy
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.core.checkpoint import save_checkpoint
from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.eval.tasks import gsm8k_mini
from omni.train.loop import train
from omni.train.rollout import answer_text, prompt_ids, sample_group, token_logprobs
from omni.train.sft import load_base, load_task


def problem_source(cfg):
    """(draw(rng) -> item, score): data.path is 'task:<name>' or a GSM8K-style .jsonl file."""
    path = cfg.data.path or "task:gsm8k-mini"
    if path.startswith("task:"):
        task = load_task(path.removeprefix("task:"))
        return task.make_item, task.score
    items = gsm8k_mini.eval_items(10**9, path=cfg.resolve(path))
    return (lambda rng: rng.choice(items)), gsm8k_mini.score


def cut(row, stop):
    """A sampled answer as a token list, up to and including the stop token."""
    row = row.tolist()
    return row[:row.index(stop) + 1] if stop in row else row


def build_pairs(model, tok, draw, score, n_pairs, samples=4, temperature=1.0, seed=0,
                max_new_tokens=24):
    """On-policy pairs {"prompt", "chosen", "rejected"} (token lists), ranked by score."""
    stop, pad, rng = tok.special["<|im_end|>"], tok.special["<|pad|>"], random.Random(seed)
    gen, pairs = torch.Generator().manual_seed(seed), []
    for _ in range(20 * n_pairs):
        if len(pairs) == n_pairs:
            break
        item = draw(rng)
        prompt = prompt_ids(tok, item["prompt"])
        tokens = sample_group(model, prompt, samples, max_new_tokens, temperature, stop, pad,
                              gen).cpu()
        ranked = [(score(answer_text(tok, row, stop), item), row) for row in tokens]
        good = [cut(row, stop) for s, row in ranked if s == 1.0]
        bad = [cut(row, stop) for s, row in ranked if s < 1.0]
        if not good and "answer" in item:  # never right: the worked solution is the chosen one
            good = [tok.encode(item["answer"]) + [stop]]
        if good and bad:
            pairs.append({"prompt": prompt, "chosen": good[0], "rejected": bad[0]})
    return pairs


def sequence_logprob(model, ids, mask):
    """Sum of log-probabilities of the answer tokens; mask (B, T - 1) lines up with ids[:, 1:]."""
    return (token_logprobs(model, ids) * mask).sum(dim=1)


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=0.1):
    """(mean DPO loss, chosen reward, rejected reward); rewards are beta * log-ratio shifts."""
    chosen_reward = beta * (chosen - ref_chosen)
    rejected_reward = beta * (rejected - ref_rejected)
    loss = -F.logsigmoid(chosen_reward - rejected_reward).mean()
    return loss, chosen_reward.detach(), rejected_reward.detach()


class DPOModel(nn.Module):
    """A policy and its frozen reference; forward returns (chosen-minus-rejected reward, loss)."""

    def __init__(self, policy, beta=0.1, nll_weight=0.0):
        super().__init__()
        self.policy, self.beta, self.nll_weight = policy, beta, nll_weight
        self.ref = copy.deepcopy(policy).eval().requires_grad_(False)

    def forward(self, batch, targets=None):
        """batch: chosen and rejected ids (B, T) with answer masks (B, T - 1)."""
        chosen = sequence_logprob(self.policy, batch["chosen"], batch["chosen_mask"])
        rejected = sequence_logprob(self.policy, batch["rejected"], batch["rejected_mask"])
        with torch.no_grad():
            ref_c = sequence_logprob(self.ref, batch["chosen"], batch["chosen_mask"])
            ref_r = sequence_logprob(self.ref, batch["rejected"], batch["rejected_mask"])
        loss, r_c, r_r = dpo_loss(chosen, rejected, ref_c, ref_r, self.beta)
        nll = -(chosen / batch["chosen_mask"].sum(dim=1)).mean()  # per-token, chosen only
        return r_c - r_r, loss + self.nll_weight * nll


def pad_answers(rows, pad_id, device):
    """Prompt + answer rows -> (ids (B, T), answer mask (B, T - 1))."""
    width = max(len(p) + len(a) for p, a in rows)
    ids = torch.full((len(rows), width), pad_id)
    mask = torch.zeros(len(rows), width - 1)
    for i, (p, a) in enumerate(rows):
        ids[i, :len(p) + len(a)] = torch.tensor(p + a)
        mask[i, len(p) - 1:len(p) + len(a) - 1] = 1  # position t predicts token t + 1
    return ids.to(device), mask.to(device)


class PreferenceData:
    """Pairs -> batches for DPOModel; a few pairs are held out for validation."""

    def __init__(self, pairs, pad_id, val_fraction=0.1, seed=0):
        n_val = max(1, int(len(pairs) * val_fraction))
        self.pools = {"val": pairs[:n_val], "train": pairs[n_val:]}
        self.pad, self.rng = pad_id, random.Random(seed)

    def get_batch(self, split, batch_size, seq_len, device=DEVICE):
        """(batch dict, None): the loss needs no separate targets."""
        pick = [self.rng.choice(self.pools[split]) for _ in range(batch_size)]
        chosen, c_mask = pad_answers([(p["prompt"], p["chosen"]) for p in pick], self.pad, device)
        rejected, r_mask = pad_answers([(p["prompt"], p["rejected"]) for p in pick], self.pad,
                                       device)
        return {"chosen": chosen, "chosen_mask": c_mask, "rejected": rejected,
                "rejected_mask": r_mask}, None


def save_policy(policy, tok, cfg, run_dir):
    """Write the policy as a plain checkpoint folder, with its tokenizer."""
    folder = run_dir / "checkpoints" / "policy"
    save_checkpoint(folder, policy, config=cfg)
    tok.save(folder / "tokenizer.json")
    return folder


def train_dpo(cfg, pairs=None, resume=None, hooks=None, device=DEVICE):
    """DPO from train.init_from; returns (DPOModel, tokenizer, data, summary)."""
    seed_everything(cfg.run.seed)
    policy, tok = load_base(cfg, device)
    if pairs is None:
        draw, score = problem_source(cfg)
        pairs = build_pairs(policy, tok, draw, score, cfg.dpo.pairs, cfg.dpo.samples,
                            seed=cfg.run.seed)
    model = DPOModel(policy, cfg.dpo.beta, cfg.dpo.nll_weight)
    data, run_dir = PreferenceData(pairs, tok.special["<|pad|>"]), make_run_dir(cfg)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    save_policy(model.policy, tok, cfg, run_dir)
    return model, tok, data, summary
