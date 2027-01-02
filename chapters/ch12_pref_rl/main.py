# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 12: Preferences and reinforcement learning
#
# **In one sentence:** you will improve a fine-tuned model past its training examples, first by
# showing it pairs of better and worse answers, then by letting it practice against a checker.
#
# **Everyday analogy:** a student learns from worked examples, then from a teacher who marks two
# attempts "this one is better", and finally from practice problems with an answer key.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Fine-tuned model, Chapter 11] --> B[Sample answers]
#     B --> C[Checker: right or wrong]
#     C --> D[Pairs: better, worse]
#     D --> E[DPO]
#     C --> F[Group scores]
#     F --> G[GRPO]
#     E --> H[Math accuracy]
#     G --> H
#     classDef data fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class B,C,D,F data
#     class A,E,G model
#     class H out
# ```
#
# Fine-tuning copies examples. It cannot teach the model to prefer one of its own answers over
# another. **Direct Preference Optimization (DPO)** learns from pairs: raise the better answer,
# lower the worse one. **Group Relative Policy Optimization (GRPO)**, the method behind
# DeepSeek-R1, is reinforcement learning (RL): the model answers each question several times, a
# checker scores the answers, and the better-than-average ones are reinforced.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | write a math checker, sample answers fast with a key-value cache, train with DPO and GRPO, and watch for reward hacking |
# | **You need** | Chapter 11 (fine-tuning) and Chapter 06 (the key-value cache) |
# | **Reading time** | about 90 minutes |
# | **Compute** | about 5 minutes on a laptop CPU. Full run: about 6 hours on one 24 GB GPU. |
# | **Tracks** | required for every track |

# %% [markdown]
# ## Setup
#
# We start from Chapter 11's fine-tuned model. We load the one that Chapter 11 saved, or make it now
# if it is missing (about 3 minutes, including Chapter 06's base model).

# %%
import os
import random
import time

import torch

from omni.core.checkpoint import find_checkpoint
from omni.core.config import load_config
from omni.train.stages import pretrain_modern, sft

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
BASE, CHAT = "runs/ch06-smoke/checkpoints/last", "runs/ch11-sft-smoke/checkpoints/last"


def make(stage, config, overrides):
    """Run a stage and return its checkpoint; a quick run saves apart from the real one."""
    cfg = load_config(config, ["run.out_dir=../../runs", *overrides])
    if SMOKE:  # e.g. ch11-quick instead of ch11-sft-smoke
        cfg.train.max_steps = cfg.eval.every_steps = 20
        cfg.run.name = cfg.run.name.split("-")[0] + "-quick"
    stage.run(cfg)
    return f"runs/{cfg.run.name}/checkpoints/last"


if not find_checkpoint(f"../../{CHAT}"):
    if not find_checkpoint(f"../../{BASE}"):
        BASE = make(pretrain_modern, "../ch06_modern_arch/configs/smoke.toml", [])
    CHAT = make(sft, "../ch11_sft_lora/configs/smoke.toml", [f"train.init_from={BASE}"])
print(f"fine-tuned model: {CHAT}")

# %% [markdown]
# ## 1. A task with an answer key
#
# GSM8K is a set of 8,500 grade-school math word problems. Each solution ends with a line such as
# `#### 72`, so a program can read off the final answer and check it. That makes it a favorite for
# reinforcement learning: the reward needs no human and no judge model.
#
# Real GSM8K problems are far too hard for a model this small. So the smoke run uses problems in
# the same format, with one step of adding or taking away, and numbers below 20:
#
# ```text
# Ana has 7 pens and gets 5 more. How many pens does Ana have now?
# 7 + 5 = 12. #### 12
# ```
#
# The full run uses the real GSM8K test set (MIT license) through the same functions. Like
# Chapter 11's task, the module exposes `make_dialogue`, `eval_items` and `score`. This becomes
# `omni/eval/tasks/gsm8k_mini.py`.

# %% tags=["export=omni/eval/tasks/gsm8k_mini.py"]
import json
import random
import re

NAMES = ["Tom", "Ana", "Ben", "Mia", "Sam", "Zoe", "Leo", "Ivy"]
THINGS = ["apples", "books", "coins", "pens", "cards", "eggs"]


def make_item(rng):
    """One word problem: {"prompt", "answer" (worked, ends with #### n), "gold"}."""
    name, things, a, b = rng.choice(NAMES), rng.choice(THINGS), rng.randint(2, 9), rng.randint(1, 9)
    if rng.random() < 0.5:
        q, work, gold = f"{name} has {a} {things} and gets {b} more.", f"{a} + {b}", a + b
    else:
        q, work, gold = f"{name} has {a + b} {things} and gives away {b}.", f"{a + b} - {b}", a
    prompt = f"{q} How many {things} does {name} have now?"
    return {"prompt": prompt, "answer": f"{work} = {gold}. #### {gold}", "gold": gold}


def extract_answer(text):
    """The number after the last '####', as an int (commas allowed), or None."""
    found = re.findall(r"####\s*(-?[\d,]*\d)", text)
    return int(found[-1].replace(",", "")) if found else None


def score(response, item):
    """1.0 if the response's final answer equals the gold answer, else 0.0."""
    return float(extract_answer(response) == item["gold"])

# %% [markdown]
# The rest of the module turns items into training conversations, and reads real GSM8K files.

# %% tags=["export=omni/eval/tasks/gsm8k_mini.py"]


def make_dialogue(rng):
    """A training conversation: a word problem and its worked answer."""
    item = make_item(rng)
    return [{"role": "user", "content": item["prompt"]},
            {"role": "assistant", "content": item["answer"]}]


def from_gsm8k(record):
    """A real GSM8K record {"question", "answer"} as an item."""
    return {"prompt": record["question"], "answer": record["answer"],
            "gold": extract_answer(record["answer"])}


def eval_items(n=200, seed=12345, path=None):
    """n held-out problems: made up from a fixed seed, or the first n of a GSM8K .jsonl file."""
    if path:
        with open(path, encoding="utf-8") as f:
            return [from_gsm8k(json.loads(line)) for line in f if line.strip()][:n]
    rng = random.Random(seed)
    return [make_item(rng) for _ in range(n)]


def write_dialogues(src, dst):
    """Turn a GSM8K .jsonl file into conversations for Chapter 11's fine-tuning data."""
    with open(dst, "w", encoding="utf-8") as out:
        for item in eval_items(10**9, path=src):
            messages = [{"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "content": item["answer"]}]
            out.write(json.dumps({"messages": messages}) + "\n")

# %% [markdown]
# The checker only reads the final answer. Working that ends in the wrong number gets nothing.

# %%
from omni.eval.tasks import gsm8k_mini

item = gsm8k_mini.make_item(random.Random(4))
print(item["prompt"], "->", item["answer"])
for response in [item["answer"], "I think 3.", f"#### {item['gold'] + 1}", "#### 1,000"]:
    print(f"  {response!r}: answer {gsm8k_mini.extract_answer(response)}, "
          f"score {gsm8k_mini.score(response, item)}")

# %% [markdown]
# ## 2. Rewards you can verify
#
# A **reward** is a number for one answer. With an answer key we need no reward model: the reward
# is 1 for the right final answer and 0 otherwise. A small **format reward** (0.1) for ending with
# `#### <number>` helps early on, when few answers are right. Keep it small: otherwise the model
# learns to write the format and stop thinking. We also write a careless reward, which we use in
# section 7 to see reward hacking. This becomes `omni/train/rewards.py`.

# %% tags=["export=omni/train/rewards.py"]
import re

from omni.eval.tasks.gsm8k_mini import extract_answer


def correctness(text, gold):
    """1.0 if the final answer is right."""
    return float(extract_answer(text) == gold)


def format_reward(text):
    """1.0 if the text ends with '#### <number>'."""
    return float(re.search(r"####\s*-?[\d,]*\d\s*$", text) is not None)


def math_reward(text, gold, format_weight=0.1):
    """Correctness plus a small bonus for the answer format."""
    return correctness(text, gold) + format_weight * format_reward(text)


def careless_reward(text, gold):
    """1.0 if the right number appears anywhere: a reward that can be gamed (section 7)."""
    return float(str(gold) in re.findall(r"-?\d+", text))

# %% [markdown]
# ## 3. A rollout engine
#
# Both methods need **rollouts**: answers sampled from the model being trained. Sampling is most of
# the cost of reinforcement learning, so we make it fast in two ways:
#
# - **A group per prompt.** All answers to one prompt start from the same tokens, so we sample them
#   as one batch, with no padding at all.
# - The key-value cache from Chapter 06: each step feeds one new token per answer instead of
#   the whole text again.
#
# Once an answer writes the stop token (`<|im_end|>`), it keeps receiving padding, which the loss
# later ignores. `use_cache=False` runs the slow way; with the same random generator both ways give
# the same tokens, which the tests check. This becomes `omni/train/rollout.py`.

# %% tags=["export=omni/train/rollout.py"]
import torch
import torch.nn.functional as F

from omni.train.chat_template import encode_chat


def prompt_ids(tok, question):
    """A user question in the chat template, ending with an open assistant turn."""
    messages = [{"role": "user", "content": question}]
    return encode_chat(tok, messages, add_generation_prompt=True)[0]


def pick(logits, temperature, generator=None):
    """Next tokens (n, 1): greedy at temperature 0, else sampled from the softened distribution."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = F.softmax(logits.float() / temperature, dim=-1)
    if generator is not None and generator.device != probs.device:  # a seeded CPU generator
        picked = torch.multinomial(probs.to(generator.device), 1, generator=generator)
        return picked.to(probs.device)
    return torch.multinomial(probs, 1, generator=generator)

# %% [markdown]
# `sample_group` is the engine itself: one batch of n copies of the prompt, then one token per step.

# %% tags=["export=omni/train/rollout.py"]


@torch.no_grad()
def sample_group(model, prompt, n, max_new_tokens, temperature, stop_id, pad_id, generator=None,
                 use_cache=True):
    """n answers to one prompt, sampled together: (n, T) tokens, padding after stop_id."""
    device = next(model.parameters()).device
    ids = torch.tensor([prompt] * n, device=device)
    cache = model.new_cache() if use_cache else None
    logits = model(ids, cache=cache)[0][:, -1]
    done, out = torch.zeros(n, dtype=torch.bool, device=device), []
    for _ in range(max_new_tokens):
        token = pick(logits, temperature, generator)
        token[done] = pad_id
        out.append(token)
        done |= token[:, 0] == stop_id
        if done.all():
            break
        if use_cache:
            logits = model(token, cache=cache)[0][:, -1]
        else:
            ids = torch.cat([ids, token], dim=1)
            logits = model(ids)[0][:, -1]
    return torch.cat(out, dim=1)

# %% [markdown]
# Three more helpers: which answer tokens count (up to and including the stop token), the text of
# an answer, and the log-probability the model gives each token of a sequence. The last one is the
# heart of both DPO and GRPO.

# %% tags=["export=omni/train/rollout.py"]


def answer_mask(tokens, stop_id):
    """1.0 for answer tokens up to and including the first stop_id, 0.0 after it."""
    stopped = (tokens == stop_id).long().cumsum(dim=1)
    return ((stopped == 0) | ((stopped == 1) & (tokens == stop_id))).float()


def answer_text(tok, tokens, stop_id):
    """The text of one answer row, without the stop token and padding."""
    row = tokens.tolist()
    return tok.decode(row[:row.index(stop_id)] if stop_id in row else row)


def token_logprobs(model, ids):
    """(B, T - 1) log-probabilities of ids[:, 1:], each given the tokens before it."""
    logits = model(ids)[0][:, :-1].float()
    return torch.log_softmax(logits, dim=-1).gather(-1, ids[:, 1:, None])[..., 0]


def pass_rate(model, tok, items, score, temperature=0.0, max_new_tokens=16, generator=None):
    """Mean score of one answer per item (greedy at temperature 0)."""
    stop, pad = tok.special["<|im_end|>"], tok.special["<|pad|>"]
    was_training = model.training
    model.eval()
    total = 0.0
    for item in items:
        tokens = sample_group(model, prompt_ids(tok, item["prompt"]), 1, max_new_tokens,
                              temperature, stop, pad, generator)
        total += score(answer_text(tok, tokens[0], stop), item)
    model.train(was_training)
    return total / len(items)

# %% [markdown]
# ## 4. Teach the answer format first
#
# Reinforcement learning only works if some answers are already right: a model that never gets a
# reward never learns. So we first fine-tune Chapter 11's model on a few hundred worked problems,
# with Chapter 11's `train_sft` and the `task:gsm8k-mini` data. We stop early on purpose: about
# half the answers are right, which leaves room to improve. Train longer and fine-tuning alone gets
# 96% of these easy problems right, and reinforcement learning has nothing left to add.
#
# We measure two numbers on 200 held-out problems. **Greedy accuracy** takes the most likely token
# each time. **Sampled accuracy** draws at temperature 1, the way rollouts do.

# %%
from omni.train.rollout import pass_rate
from omni.train.sft import train_sft

sft_cfg = load_config("configs/sft_smoke.toml", ["run.out_dir=../../runs",
                                                 f"train.init_from={CHAT}"])
if SMOKE:  # a quick run saves apart from the real one
    sft_cfg.train.max_steps, sft_cfg.eval.every_steps, sft_cfg.run.name = 10, 10, "ch12-quick"
start = time.perf_counter()
model, tok, _, _ = train_sft(sft_cfg)
items = gsm8k_mini.eval_items(40 if SMOKE else 200)
gen = torch.Generator().manual_seed(0)
scores = {"warm-up": (pass_rate(model, tok, items, gsm8k_mini.score),
                      pass_rate(model, tok, items, gsm8k_mini.score, 1.0, generator=gen))}
print(f"fine-tuned in {time.perf_counter() - start:.0f} s; greedy accuracy "
      f"{scores['warm-up'][0]:.0%}, sampled accuracy {scores['warm-up'][1]:.0%}")
WARM = f"runs/{sft_cfg.run.name}/checkpoints/last"  # DPO and GRPO start here

# %% [markdown]
# ## 5. DPO: learn from pairs
#
# ### Preference pairs
#
# A preference pair is a prompt with a **chosen answer** and a **rejected answer**. Chat models learn
# from pairs that people ranked; we let the checker rank. For each problem we sample four answers
# from the model itself; if at least one is right and one is wrong, the first of each makes a pair.
# Pairs from the model's own answers are called **on-policy**: they show it the mistakes it
# actually makes. When none of the four is right, the answer key's worked solution is the chosen
# answer, so even a weak model gets pairs.

# %% tags=["export=omni/train/dpo.py"]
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

# %% [markdown]
# `build_pairs` samples answers until it has enough pairs; `cut` drops the padding after the stop
# token. It gives up after 20 tries per pair, in
# case the model is almost always right or almost always wrong.

# %% tags=["export=omni/train/dpo.py"]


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

# %% [markdown]
# Make 256 pairs from the warmed-up model and look at one.

# %%
from omni.train.dpo import build_pairs

start = time.perf_counter()
pairs = build_pairs(model, tok, gsm8k_mini.make_item, gsm8k_mini.score, 32 if SMOKE else 256)
print(f"{len(pairs)} pairs in {time.perf_counter() - start:.0f} s")
print("prompt:  ", tok.decode(pairs[0]["prompt"]).split("\n")[1].removesuffix("<|im_end|>"))
print("chosen:  ", tok.decode(pairs[0]["chosen"]))
print("rejected:", tok.decode(pairs[0]["rejected"]))

# %% [markdown]
# ### The DPO loss
#
# Let $\log \pi(y)$ be the sum of the log-probabilities the model gives answer $y$'s tokens, and
# $\log \pi_{ref}(y)$ the same for a frozen copy, the **reference model**. DPO's loss for one pair
# is
#
# $$-\log \sigma\Big(\beta \big[(\log \pi(y_c) - \log \pi_{ref}(y_c)) - (\log \pi(y_r) -
# \log \pi_{ref}(y_r))\big]\Big)$$
#
# Read it as: the chosen answer should gain more probability, relative to the reference, than the
# rejected one. $\beta$ (0.1 here) sets how far the model may move from the reference. The DPO
# paper shows this is the same goal as reinforcement learning with a reward model and a
# Kullback–Leibler (KL) penalty, without training the reward model.

# %% tags=["export=omni/train/dpo.py"]


def sequence_logprob(model, ids, mask):
    """Sum of log-probabilities of the answer tokens; mask (B, T - 1) lines up with ids[:, 1:]."""
    return (token_logprobs(model, ids) * mask).sum(dim=1)


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=0.1):
    """(mean DPO loss, chosen reward, rejected reward); rewards are beta * log-ratio shifts."""
    chosen_reward = beta * (chosen - ref_chosen)
    rejected_reward = beta * (rejected - ref_rejected)
    loss = -F.logsigmoid(chosen_reward - rejected_reward).mean()
    return loss, chosen_reward.detach(), rejected_reward.detach()

# %% [markdown]
# `DPOModel` holds the model being trained (the **policy**) and the frozen reference, and returns
# the loss, so Chapter 05's training loop runs DPO unchanged. `PreferenceData` pads pairs into
# batches. The optional `nll_weight` adds ordinary fine-tuning loss on the chosen answers; you
# will see why below.

# %% tags=["export=omni/train/dpo.py"]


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

# %% [markdown]
# Each row of a batch is a prompt followed by an answer. The mask marks the answer tokens, shifted
# by one, because position t predicts token t + 1.

# %% tags=["export=omni/train/dpo.py"]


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

# %% [markdown]
# `train_dpo` loads the starting model, builds pairs (or takes the ones you pass), trains, and
# saves the policy alone in `checkpoints/policy`: a plain model for chat and evaluation.

# %% tags=["export=omni/train/dpo.py"]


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

# %% [markdown]
# ### A trap: both answers can go down
#
# Train once with plain DPO, and once with the extra fine-tuning term. Watch the chosen answers'
# log-probability compared with the reference, and the accuracy.

# %%
from omni.train.dpo import sequence_logprob, train_dpo

for nll_weight in (0.0, 1.0):
    dpo_cfg = load_config("configs/dpo_smoke.toml",
                          ["run.out_dir=../../runs", f"train.init_from={WARM}",
                           f"dpo.nll_weight={nll_weight}", f"run.name=ch12-dpo-nll{nll_weight:g}"])
    if SMOKE:
        dpo_cfg.train.max_steps = dpo_cfg.eval.every_steps = 5
    dpo, tok, data, _ = train_dpo(dpo_cfg, pairs=pairs)
    batch, _ = data.get_batch("val", 64, 0)
    with torch.no_grad():
        shift = (sequence_logprob(dpo.policy, batch["chosen"], batch["chosen_mask"])
                 - sequence_logprob(dpo.ref, batch["chosen"], batch["chosen_mask"])).mean()
    greedy = pass_rate(dpo.policy, tok, items, gsm8k_mini.score)
    sampled = pass_rate(dpo.policy, tok, items, gsm8k_mini.score, 1.0, generator=gen)
    scores[f"DPO, nll {nll_weight:g}"] = (greedy, sampled)
    print(f"nll_weight {nll_weight:g}: chosen log-prob {shift:+.1f} vs. the reference; greedy "
          f"accuracy {greedy:.0%}, sampled {sampled:.0%}")

# %% [markdown]
# Plain DPO only cares about the *gap* between chosen and rejected. Here a right and a wrong
# answer share almost every token: "7 + 5 = 12" against "7 + 5 = 13". So the cheapest way to widen
# the gap is to push both down, and the model gets worse. This is a known failure on math and code.
# Adding the fine-tuning loss on the chosen answer keeps it up; Meta's iterative reasoning
# preference optimization uses exactly this mix. Even then, DPO gains little on this task: it stays
# within a few points of the warm-up. Pairs collected once go stale as the model changes.

# %% [markdown]
# ## 6. GRPO: practice against the checker
#
# DPO learns from pairs collected once. GRPO keeps sampling from the current model while it
# trains, so it always practices on its own latest mistakes. Each step:
#
# 1. Take a few problems, and sample a **group** of G answers to each (G = 8 here).
# 2. Score every answer with the reward.
# 3. Compare each answer with its own group: its **advantage** is its reward minus the group's
#    mean, divided by the group's standard deviation. Above-average answers get a positive
#    advantage.
# 4. Raise the log-probability of each token in proportion to its answer's advantage.
#
# The group replaces the separate value model that older methods such as proximal policy
# optimization (PPO) train, which halves the memory. A group where every answer scores the same
# teaches nothing: all its advantages are zero.

# %% tags=["export=omni/train/grpo.py"]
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

# %% [markdown]
# ### The loss
#
# For each answer token, the loss multiplies the probability ratio between the current model and
# the one that sampled the answer by the advantage. As in PPO, the ratio is *clipped* to
# $[1 - \epsilon, 1 + \epsilon]$, so one update cannot move the model too far. We sample and update
# once per step, so the ratio is 1, but its gradient is the policy gradient. A penalty of
# $\beta \times$ KL keeps the model near the reference. We average over each answer's tokens, then
# over answers.

# %% tags=["export=omni/train/grpo.py"]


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

# %% [markdown]
# `Rollouts` plays the part of the data: each call samples fresh groups from the current policy,
# scores them and computes advantages. The reward reads the gold answer, so it works for any item
# with one: made-up problems, or real GSM8K ones from a file (`problem_source`). That is all it takes for Chapter 05's loop to run
# reinforcement learning. It also remembers the mean reward of each step.

# %% tags=["export=omni/train/grpo.py"]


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

# %% [markdown]
# `get_batch` samples a group for each of `batch_size` problems and pads them into one batch. Only
# training batches count toward the reward history.

# %% tags=["export=omni/train/grpo.py"]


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

# %% [markdown]
# `train_grpo` wires it up, prints the mean reward as it goes, and saves the policy alone.

# %% tags=["export=omni/train/grpo.py"]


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

# %% [markdown]
# Train with GRPO from the warmed-up model, then measure. GRPO raises the reward of *sampled*
# answers, so sampled accuracy is the number to watch. Greedy accuracy usually rises too, but more
# noisily: across five seeds we saw changes from −2 to +19 points, against +5 to +15 for sampled.

# %%
from omni.train.grpo import train_grpo

grpo_cfg = load_config("configs/smoke.toml", ["run.out_dir=../../runs", f"train.init_from={WARM}"])
if SMOKE:
    grpo_cfg.train.max_steps = grpo_cfg.eval.every_steps = grpo_cfg.log.every_steps = 2
    grpo_cfg.run.name = "ch12-grpo-quick"
start = time.perf_counter()
grpo, tok, rollouts, _ = train_grpo(grpo_cfg)
scores["GRPO"] = (pass_rate(grpo.policy, tok, items, gsm8k_mini.score),
                  pass_rate(grpo.policy, tok, items, gsm8k_mini.score, 1.0, generator=gen))
print(f"trained in {time.perf_counter() - start:.0f} s")
for name, (greedy, sampled) in scores.items():
    print(f"{name:<12} greedy accuracy {greedy:4.0%}, sampled accuracy {sampled:4.0%}")

# %% [markdown]
# ## 7. Pitfalls: reward hacking and drifting away
#
# ### Reward hacking
#
# A model optimizes the reward you wrote, not the one you meant. Our careless reward pays if the
# right number appears anywhere. A model that lists every number from 0 to 20 always gets it.
# GRPO finds holes like this within a few hundred steps, so test every reward against gaming
# answers before training.

# %%
from omni.train.rewards import careless_reward, math_reward

hack = " ".join(str(n) for n in range(21))
honest = item["answer"]
for name, text in [("honest answer", honest), ("number list", hack)]:
    print(f"{name:<14} careless reward {careless_reward(text, item['gold'])}, "
          f"strict reward {math_reward(text, item['gold']):.1f}")

# %% [markdown]
# ### Drifting away from the reference
#
# Without the KL penalty, the policy can drift into text the reference finds very unlikely: it may
# keep the reward up while forgetting how to talk. With too strong a penalty, it cannot move. Watch
# the KL in the log: it should grow slowly and stay small, like the 0.0x values above. A sudden
# jump, a reward that suddenly falls, or answers that all look the same are signs of collapse:
# lower the learning rate or raise `grpo.kl_coef`.

# %%
print(f"mean KL to the reference after GRPO: {grpo.kl:.3f}")

# %% [markdown]
# ## 8. The stages and the whole chapter
#
# Two stages wrap the training functions: `omni train dpo` and `omni train grpo`. Both save a plain
# model in `checkpoints/policy`, which `omni chat` loads with the chat template:
#
# ```bash
# omni train sft  --config chapters/ch12_pref_rl/configs/sft_smoke.toml
# omni train grpo --config chapters/ch12_pref_rl/configs/smoke.toml
# omni chat --ckpt runs/ch12-grpo-smoke/checkpoints/policy \
#     --prompt "Tom has 3 pens and gets 4 more. How many pens does Tom have now?"
# ```

# %% tags=["export=omni/train/stages/dpo.py"]
from omni.core.device import DEVICE
from omni.train.dpo import train_dpo


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """DPO on on-policy pairs from the task in data.path; the policy lands in checkpoints/policy."""
    return train_dpo(cfg, resume=resume, hooks=hooks, device=device)[3]

# %% [markdown]
# The GRPO stage is the same shape.

# %% tags=["export=omni/train/stages/grpo.py"]
from omni.core.device import DEVICE
from omni.train.grpo import train_grpo


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """GRPO against the task in data.path; the policy lands in checkpoints/policy."""
    return train_grpo(cfg, resume=resume, hooks=hooks, device=device)[3]

# %% [markdown]
# The function below runs GRPO from a config and reports the accuracy before and after. It goes
# into `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Run GRPO from a config; report greedy and sampled math accuracy before and after."""
    import argparse

    import torch

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE
    from omni.eval.tasks import gsm8k_mini
    from omni.train.grpo import train_grpo
    from omni.train.rollout import pass_rate
    from omni.train.sft import load_base

    parser = argparse.ArgumentParser(description="Chapter 12: preferences and RL")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    items = gsm8k_mini.eval_items(200)

    def accuracy(model, tok):
        """(greedy, sampled) accuracy on the 200 held-out problems."""
        gen = torch.Generator().manual_seed(0)
        return (pass_rate(model, tok, items, gsm8k_mini.score),
                pass_rate(model, tok, items, gsm8k_mini.score, 1.0, generator=gen))

    before = accuracy(*load_base(cfg, args.device))
    model, tok, rollouts, _ = train_grpo(cfg, resume=resolve_resume(args.resume, cfg),
                                          device=args.device)
    after = accuracy(model.policy, tok)
    print(f"greedy accuracy {before[0]:.0%} -> {after[0]:.0%}; "
          f"sampled accuracy {before[1]:.0%} -> {after[1]:.0%}")


# %% [markdown]
# Run it here with the smoke config and fewer steps.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs", "run.name=ch12-summary",
      f"train.init_from={WARM}", f"train.max_steps={2 if SMOKE else 30}",
      "eval.every_steps=1000", "log.every_steps=10"])

# %% [markdown]
# **Expected output** (30 steps; the smoke config's 120 reach 64% and 40%)
#
# ```text
# greedy accuracy 56% -> 60%; sampled accuracy 32% -> 36%
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | DPO lowers accuracy while its loss falls | Chosen and rejected answers both lose probability | Add fine-tuning loss on the chosen answers (`dpo.nll_weight`) |
# | GRPO's reward never moves | Every answer in a group scores the same, so all advantages are 0 | Fine-tune first until some answers are right; use easier problems |
# | Reward climbs, real accuracy does not | Reward hacking | Test the reward on gaming answers; check samples by eye |
# | Answers get very long | Averaging per answer rewards long wrong answers less harshly | Cap the length; see Dr. GRPO in bonus 02 |
# | KL jumps, then the text turns to nonsense | Learning rate too high, or no KL penalty | Lower the rate; raise `grpo.kl_coef` |
# | Training is slow | Sampling dominates | Use the key-value cache; sample groups as one batch |

# %% [markdown]
# ## Scale-up path
#
# - **Real problems:** start from Chapter 11's SmolTalk model, fine-tune on GSM8K's training set
#   (`configs/sft_full.toml`), then run GRPO on it (`configs/full.toml`); score on the GSM8K test
#   set (`configs/eval.toml`).
# - **Faster rollouts:** batch groups from many prompts with padding and attention masks, or
#   sample with a serving engine (Chapter 23); keep a copy of the weights there and refresh it
#   every step.
# - **Better objectives:** Dr. GRPO, decoupled clip and dynamic sampling policy optimization
#   (DAPO), and group sequence policy optimization (GSPO) fix GRPO's length bias and steady long
#   answers (bonus 02). A learned reward model handles tasks without an answer key (bonus 01).

# %% [markdown]
# ## Recap
#
# - A checker that reads the final answer gives a reward with no human in the loop.
# - DPO learns from chosen and rejected pairs, relative to a frozen reference model.
# - On math, plain DPO can push both answers down; a fine-tuning term on the chosen one stops it.
# - GRPO samples a group per question and reinforces answers that beat their group's average.
# - Rewards get hacked and policies drift: test rewards, and watch the KL.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** inspect preference pairs and find the token where chosen and rejected first
#    differ.
# 2. **Core:** add a length penalty to the reward.
# 3. **Stretch:** write the sequence-level loss of GSPO.
#
# ## Further reading
#
# - [Fine-tuning and post-training](../../docs/resources.md#6-fine-tuning-and-post-training-sft-dpo-rl):
#   DPO, GRPO and the libraries that run them at scale.
# - [Evaluation](../../docs/resources.md#11-evaluation): math and reasoning benchmarks, and how
#   to avoid fooling yourself.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
