"""Reference checks for Chapter 12: DPO and GRPO math, the KL estimator, rewards and the checker."""

import math

import pytest
import torch

from omni.eval.tasks import gsm8k_mini
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.train.dpo import DPOModel, dpo_loss
from omni.train.grpo import group_advantages, grpo_loss, kl_estimate
from omni.train.rewards import careless_reward, correctness, format_reward, math_reward
from omni.train.rollout import answer_mask


def test_dpo_loss_matches_a_hand_computed_two_example_batch():
    chosen, rejected = torch.tensor([-1.0, -2.0]), torch.tensor([-3.0, -1.0])
    ref_c, ref_r = torch.tensor([-1.5, -2.0]), torch.tensor([-2.5, -1.5])
    loss, r_c, r_r = dpo_loss(chosen, rejected, ref_c, ref_r, beta=0.1)
    # margins: 0.1 * ((0.5) - (-0.5)) = 0.1 and 0.1 * ((0) - (0.5)) = -0.05
    expected = (math.log(1 + math.exp(-0.1)) + math.log(1 + math.exp(0.05))) / 2
    assert loss.item() == pytest.approx(expected, abs=1e-6)
    assert torch.allclose(r_c, torch.tensor([0.05, 0.0])) and torch.allclose(
        r_r, torch.tensor([-0.05, 0.05]))


def test_reference_model_stays_frozen_while_the_policy_learns():
    torch.manual_seed(0)
    policy = ModernGPT(ModernConfig(vocab_size=20, seq_len=16, d_model=16, n_layers=1, n_heads=2))
    model = DPOModel(policy, beta=0.1)
    ref_before = [p.clone() for p in model.ref.parameters()]
    pol_before = [p.clone() for p in model.policy.parameters()]
    ids = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
    mask = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    batch = {"chosen": ids, "chosen_mask": mask, "rejected": ids.flip(1), "rejected_mask": mask}
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.5)
    model(batch)[1].backward()
    opt.step()
    assert all(not p.requires_grad for p in model.ref.parameters())
    assert all(torch.equal(a, b) for a, b in zip(ref_before, model.ref.parameters(), strict=True))
    assert any(not torch.equal(a, b)
               for a, b in zip(pol_before, model.policy.parameters(), strict=True))


def test_group_normalized_advantages():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.5, 0.5, 0.5, 0.5]])
    adv = group_advantages(rewards)
    std = math.sqrt(1 / 3)  # unbiased standard deviation of [1, 0, 0, 1]
    assert torch.allclose(adv[0], torch.tensor([0.5, -0.5, -0.5, 0.5]) / (std + 1e-4))
    assert torch.equal(adv[1], torch.zeros(4))  # equal rewards teach nothing


def test_kl_estimator_formula_and_that_it_is_unbiased():
    logp, ref = torch.tensor([-1.0, -2.0]), torch.tensor([-1.5, -2.0])
    r = ref - logp
    assert torch.allclose(kl_estimate(logp, ref), torch.exp(r) - r - 1)
    assert kl_estimate(logp, ref)[1] == 0 and (kl_estimate(logp, ref) >= 0).all()
    torch.manual_seed(0)
    p, q = torch.tensor([0.6, 0.3, 0.1]), torch.tensor([0.2, 0.5, 0.3])
    samples = torch.multinomial(p, 200_000, replacement=True)
    estimate = kl_estimate(p.log()[samples], q.log()[samples]).mean()
    assert estimate.item() == pytest.approx((p * (p / q).log()).sum().item(), abs=0.01)


def test_grpo_loss_is_minus_the_mean_advantage_at_ratio_one_without_kl():
    logp = torch.zeros(2, 3)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    loss, kl = grpo_loss(logp, logp, logp, torch.tensor([2.0, -1.0]), mask, kl_coef=0.04)
    assert loss.item() == pytest.approx(-0.5) and kl.item() == 0


@pytest.mark.parametrize(("text", "answer"), [
    ("3 + 4 = 7. #### 7", 7), ("#### 1,234", 1234), ("#### -3", -3),
    ("first #### 5 then #### 6", 6), ("The answer is 5.", None), ("####", None),
])
def test_gsm8k_answer_extractor(text, answer):
    assert gsm8k_mini.extract_answer(text) == answer


def test_verifiable_rewards_and_a_gameable_one():
    assert correctness("2 + 2 = 4. #### 4", 4) == 1.0 and correctness("#### 5", 4) == 0.0
    assert format_reward("#### 4") == 1.0 and format_reward("#### 4 and more") == 0.0
    assert math_reward("#### 4", 4) == pytest.approx(1.1)
    assert math_reward("#### 5", 4) == pytest.approx(0.1)
    hack = " ".join(str(n) for n in range(21))
    assert careless_reward(hack, 4) == 1.0 and math_reward(hack, 4) == 0.0


def test_made_up_problems_are_right_and_fixed():
    items = gsm8k_mini.eval_items(50)
    assert items == gsm8k_mini.eval_items(50)
    assert all(gsm8k_mini.score(item["answer"], item) == 1.0 for item in items)


def test_answer_mask_keeps_the_stop_token_and_drops_padding():
    tokens = torch.tensor([[5, 6, 9, 0, 0], [5, 9, 0, 0, 0], [5, 6, 7, 8, 1]])
    expected = [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1]]
    assert answer_mask(tokens, stop_id=9).tolist() == expected
