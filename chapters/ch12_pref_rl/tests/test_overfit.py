"""Overfit tests: GRPO and DPO move a tiny model toward what is rewarded or preferred."""

import torch

from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.train.dpo import DPOModel, sequence_logprob
from omni.train.grpo import GRPOModel, group_advantages
from omni.train.rollout import answer_mask, sample_group

PROMPT, STOP, PAD, GOOD = [1, 2, 3], 9, 0, 5


def tiny():
    """A small modern model over 10 tokens."""
    torch.manual_seed(0)
    return ModernGPT(ModernConfig(vocab_size=10, seq_len=16, d_model=32, n_layers=1, n_heads=4))


def test_grpo_learns_to_say_the_rewarded_token():
    model = GRPOModel(tiny(), kl_coef=0.0)
    opt = torch.optim.Adam(model.policy.parameters(), lr=0.01)
    gen = torch.Generator().manual_seed(0)
    for _ in range(40):
        answers = sample_group(model.policy, PROMPT, 16, 2, 1.0, STOP, PAD, gen)
        rewards = (answers[:, 0] == GOOD).float()
        ids = torch.cat([torch.tensor([PROMPT] * 16), answers], dim=1)
        mask = torch.cat([torch.zeros(16, len(PROMPT) - 1), answer_mask(answers, STOP)], dim=1)
        loss = model({"ids": ids, "mask": mask, "adv": group_advantages(rewards)})[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    with torch.no_grad():
        probs = model.policy(torch.tensor([PROMPT]))[0][0, -1].softmax(-1)
    assert probs[GOOD] > 0.9


def test_dpo_prefers_the_chosen_answer_after_training():
    model = DPOModel(tiny(), beta=0.5)
    chosen, rejected = torch.tensor([PROMPT + [5, 9]]), torch.tensor([PROMPT + [6, 9]])
    mask = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    batch = {"chosen": chosen, "chosen_mask": mask, "rejected": rejected, "rejected_mask": mask}
    opt = torch.optim.Adam(model.policy.parameters(), lr=0.01)
    for _ in range(50):
        model(batch)[1].backward()
        opt.step()
        opt.zero_grad()
    with torch.no_grad():
        margin = (sequence_logprob(model.policy, chosen, mask)
                  - sequence_logprob(model.policy, rejected, mask))
    assert margin.item() > 2.0
