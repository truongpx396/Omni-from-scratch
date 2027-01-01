# GENERATED from chapters/ch12_pref_rl/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch12_pref_rl (see its README for the explanation)."""

import copy
import dataclasses
import random

import torch
import torch.nn as nn

from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.train.dpo import problem_source, save_policy
from omni.train.loop import TrainHooks, train
from omni.train.rewards import math_reward
from omni.train.rollout import answer_mask, answer_text, prompt_ids, sample_group, token_logprobs
from omni.train.sft import load_base


def group_advantages(rewards, eps=1e-4):
    """(reward - group mean) / (group std + eps), for rewards of shape (..., G)."""
    mean, std = rewards.mean(dim=-1, keepdim=True), rewards.std(dim=-1, keepdim=True)
    return (rewards - mean) / (std + eps)


def kl_estimate(logp, ref_logp):
    """Per-token estimate of KL(policy || reference): exp(r) - r - 1 with r = ref - policy."""
    r = ref_logp - logp
    return torch.exp(r) - r - 1


def grpo_loss(logp, old_logp, ref_logp, adv, mask, clip=0.2, kl_coef=0.04):
    """(loss, mean KL): clipped policy gradient with a KL penalty, averaged per answer."""
    ratio = torch.exp(logp - old_logp)
    gain = torch.minimum(ratio * adv[:, None], ratio.clamp(1 - clip, 1 + clip) * adv[:, None])
    kl = kl_estimate(logp, ref_logp)
    per_token = -(gain - kl_coef * kl)
    per_answer = (per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return per_answer.mean(), ((kl * mask).sum() / mask.sum()).detach()


class GRPOModel(nn.Module):
    """A policy and its frozen reference; forward turns a batch of rollouts into the loss."""

    def __init__(self, policy, clip=0.2, kl_coef=0.04):
        super().__init__()
        self.policy, self.clip, self.kl_coef, self.kl = policy, clip, kl_coef, 0.0
        self.ref = copy.deepcopy(policy).eval().requires_grad_(False)

    def forward(self, batch, targets=None):
        """batch: ids (N, T), answer mask (N, T - 1), advantages (N,) -> (log-probs, loss)."""
        logp = token_logprobs(self.policy, batch["ids"])
        with torch.no_grad():
            ref_logp = token_logprobs(self.ref, batch["ids"])
        loss, kl = grpo_loss(logp, logp.detach(), ref_logp, batch["adv"], batch["mask"],
                             self.clip, self.kl_coef)
        self.kl = kl.item()
        return logp, loss


class Rollouts:
    """On-policy data: get_batch samples groups from the policy, scores them, and packs them."""

    def __init__(self, model, tok, draw, g, seed=0):
        self.model, self.tok, self.draw, self.g = model, tok, draw, g
        self.rngs = {"train": random.Random(seed), "val": random.Random(seed + 10**6)}
        self.gen, self.rewards = torch.Generator().manual_seed(seed), []
        self.stop, self.pad = tok.special["<|im_end|>"], tok.special["<|pad|>"]

    def group(self, item, device):
        """Sample, score and pack one group: (ids, answer mask, advantages, rewards)."""
        prompt = prompt_ids(self.tok, item["prompt"])
        tokens = sample_group(self.model.policy, prompt, self.g.group_size, self.g.max_new_tokens,
                              self.g.temperature, self.stop, self.pad, self.gen)
        rewards = torch.tensor([math_reward(answer_text(self.tok, row, self.stop), item["gold"],
                                            self.g.format_weight) for row in tokens.cpu()])
        ids = torch.cat([torch.tensor([prompt] * len(tokens), device=tokens.device), tokens], 1)
        mask = torch.cat([torch.zeros(len(tokens), len(prompt) - 1, device=tokens.device),
                          answer_mask(tokens, self.stop)], dim=1)
        return ids, mask, group_advantages(rewards).to(device), rewards


def get_batch(self, split, batch_size, seq_len, device=DEVICE):
    """(batch dict, None) from batch_size prompts, each with a group of answers."""
    groups = [self.group(self.draw(self.rngs[split]), device)
              for _ in range(batch_size)]
    width = max(ids.shape[1] for ids, *_ in groups)
    ids = torch.cat([nn.functional.pad(i, (0, width - i.shape[1]), value=self.pad)
                     for i, *_ in groups])
    mask = torch.cat([nn.functional.pad(m, (0, width - 1 - m.shape[1])) for _, m, *_ in groups])
    if split == "train":
        self.rewards.append(torch.cat([r for *_, r in groups]).mean().item())
    return {"ids": ids, "mask": mask, "adv": torch.cat([a for _, _, a, _ in groups])}, None


Rollouts.get_batch = get_batch


def train_grpo(cfg, resume=None, hooks=None, device=DEVICE):
    """GRPO from train.init_from; returns (GRPOModel, tokenizer, rollouts, summary)."""
    seed_everything(cfg.run.seed)
    policy, tok = load_base(cfg, device)
    model = GRPOModel(policy, cfg.grpo.clip, cfg.grpo.kl_coef)
    draw = problem_source(cfg)[0]
    data, run_dir = Rollouts(model, tok, draw, cfg.grpo, cfg.run.seed), make_run_dir(cfg)
    hooks = hooks or TrainHooks()
    inner = hooks.on_step

    def on_step(step, metrics):
        """Report the mean reward of the last steps, then call the original hook."""
        if (step + 1) % cfg.log.every_steps == 0:
            recent = data.rewards[-cfg.log.every_steps:]
            print(f"step {step + 1}: mean reward {sum(recent) / len(recent):.2f}, "
                  f"KL {model.kl:.3f}")
        inner(step, metrics)

    hooks = dataclasses.replace(hooks, on_step=on_step)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    save_policy(model.policy, tok, cfg, run_dir)
    return model, tok, data, summary
