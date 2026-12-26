"""Reference checks for Chapter 20: mixed batches, placeholders, MoT, freezing and balancing."""

import copy

import torch

from omni.omni_model.balance import CARDS, MixedBatches, ModalitySampler, card_source
from omni.omni_model.stages import set_trainable
from omni.omni_model.thinker import mixture_of_transformers


def test_thinker_reads_a_mixed_batch(parts, mixed_batch):
    cfg, tok, thinker = parts
    batch, labels = mixed_batch(cfg, tok, thinker)
    logits, loss = thinker(batch, labels)
    assert logits.shape == (*batch["input_ids"].shape, tok.vocab_size) and torch.isfinite(loss)


def test_placeholders_expand_to_each_connectors_token_count(parts, mixed_batch):
    cfg, tok, thinker = parts
    batch, _ = mixed_batch(cfg, tok, thinker)
    ids, c = batch["input_ids"], thinker.connectors
    assert (ids[1] == tok.special["<|image|>"]).sum() == c["image"].n_tokens
    assert (ids[2] == tok.special["<|audio|>"]).sum() == c["audio"].n_tokens_for(batch["audio"])
    assert (ids[3] == tok.special["<|video|>"]).sum() == 2 * c["image"].n_tokens
    modality = thinker.modality_ids(ids)
    assert set(modality[1].tolist()) == {0, 1} and set(modality[3].tolist()) == {0, 3}


def test_mixture_of_transformers_starts_equal_to_the_dense_model(parts, mixed_batch):
    cfg, tok, thinker = parts
    batch, _ = mixed_batch(cfg, tok, thinker)
    mot = mixture_of_transformers(copy.deepcopy(thinker))
    with torch.no_grad():
        assert torch.allclose(mot(batch)[0], thinker(batch)[0], atol=1e-5)


def test_frozen_parameters_stay_bit_identical_after_a_step(parts, mixed_batch):
    cfg, tok, thinker = parts
    model = set_trainable(copy.deepcopy(thinker), ["connectors"])
    batch, labels = mixed_batch(cfg, tok, model)
    frozen = {k: v.clone() for k, v in model.lm.state_dict().items()}
    trained = {k: v.clone() for k, v in model.connectors.state_dict().items()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    model(batch, labels)[1].backward()
    opt.step()
    assert all(torch.equal(frozen[k], v) for k, v in model.lm.state_dict().items())
    assert any(not torch.equal(trained[k], v) for k, v in model.connectors.state_dict().items())


def test_sampler_hits_target_ratios_within_two_percent():
    weights = {"text": 0.35, "image": 0.3, "audio": 0.2, "video": 0.15}
    sampler = ModalitySampler(weights)
    picks = [sampler.next() for _ in range(997)]
    for name, share in weights.items():
        assert abs(picks.count(name) / len(picks) - share) <= 0.02


def test_mixed_batches_follow_the_sampler_and_cards_name_their_source():
    class Fixed:
        """A batcher that returns its own name."""

        def __init__(self, name):
            self.name = name

        def get_batch(self, split, batch_size, seq_len=None, device="cpu"):
            """The name, twice."""
            return self.name, self.name

    data = MixedBatches({"a": Fixed("a"), "b": Fixed("b")}, {"a": 3, "b": 1})
    assert [data.get_batch("train", 1)[0] for _ in range(8)].count("a") == 6
    assert card_source("ifeval-mini-dialogues") == ("text", "task:ifeval-mini")
    assert card_source("av-shapes-synthetic") == ("video", "synthetic:av-shapes")
    from pathlib import Path
    cards = Path(__file__).resolve().parents[3] / "data" / "cards"
    assert all((cards / f"{card}.md").exists() for card in CARDS)  # every card is on record
