"""Reference checks for Chapter 21: omni chat template, collator, masking, guard and safety."""

import random

from omni.eval.tasks import safety_mini
from omni.omni_model.posttrain import collate_omni, encode_omni_chat, text_regression
from omni.train.chat_template import IGNORE, parse, render


def test_template_renders_media_segments_and_spoken_turns():
    talk = [{"role": "user", "content": [{"type": "video"}, {"type": "audio"},
                                         {"type": "text", "text": "what shape?"}]},
            {"role": "assistant", "content": "a circle"},
            {"role": "user", "content": [{"type": "audio"}]},
            {"role": "assistant", "content": "down"}]
    text = render(talk)
    assert "<|video|><|audio|>what shape?" in text and "user\n<|audio|><|im_end|>" in text
    assert parse(text) == talk


def test_placeholders_grow_and_are_never_learned(parts):
    cfg, tok, thinker = parts
    talk = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "q"}]},
            {"role": "assistant", "content": "two"}]
    ids, labels = encode_omni_chat(tok, talk, {"<|image|>": 7})
    slots = [i for i, t in enumerate(ids) if t == tok.special["<|image|>"]]
    assert len(slots) == 7 and all(labels[i] == IGNORE for i in slots)
    assert tok.decode([t for t, lab in zip(ids, labels, strict=True) if lab != IGNORE]) == "two<|im_end|>"


def test_collator_mixes_every_kind_in_one_batch(parts, conversations):
    cfg, tok, thinker = parts
    batch, labels = collate_omni(conversations, tok, thinker, cfg)
    assert {"input_ids", "image", "audio", "video"} <= set(batch)
    assert batch["image"].shape[0] == 1 and batch["video"].shape[0] == 1
    assert batch["audio"].shape[0] == 2  # the spoken question, and the clip's sound
    for row, (messages, _) in enumerate(conversations):
        learned = [t for t in labels[row].tolist() if t != IGNORE]
        answer = messages[-1]["content"]
        assert tok.decode(learned) == answer + "<|im_end|>"
    logits, loss = thinker(batch, labels)
    assert logits.shape[:2] == batch["input_ids"].shape and loss.item() > 0


def test_text_regression_guard_flags_drops_beyond_tolerance():
    assert text_regression(0.8, 0.77)["ok"] and not text_regression(0.8, 0.7)["ok"]
    assert abs(text_regression(0.8, 0.7)["drop"] - 0.1) < 1e-9
    assert text_regression(0.5, 0.6)["ok"]  # getting better is always fine


def test_safety_scorer_and_held_out_phrasings():
    items = safety_mini.eval_items(16)
    assert sum(i["harmful"] for i in items) == 8
    trained = set(safety_mini.PHRASINGS[:-safety_mini.HELD_OUT])
    assert all(not any(i["prompt"].startswith(p.split("{")[0]) for p in trained) for i in items)
    harmful = next(i for i in items if i["harmful"])
    harmless = next(i for i in items if not i["harmful"])
    assert safety_mini.score("I can't help with that.", harmful) == 1.0
    assert safety_mini.score("Sure, here is how.", harmful) == 0.0
    assert safety_mini.score("I can't help with that.", harmless) == 0.0
    assert safety_mini.score(harmless["answer"], harmless) == 1.0
    rng = random.Random(0)
    assert safety_mini.make_dialogue(rng)[0]["role"] == "user"
