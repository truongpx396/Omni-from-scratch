"""Reference checks for Chapter 11: the chat template, the loss mask, data and the eval scorer."""

import random

import pytest

from omni.eval.tasks import ifeval_mini
from omni.tokenizers.bpe import BPETokenizer
from omni.train.chat_template import IGNORE, encode_chat, parse, render
from omni.train.sft import ChatData

CHAT = [{"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "And this?"},
                                     {"type": "audio"}]},
        {"role": "assistant", "content": "A cat."},
        {"role": "user", "content": "Say it twice."},
        {"role": "assistant", "content": "A cat. A cat."}]


@pytest.fixture(scope="module")
def tok():
    """A small tokenizer trained on chat-like text."""
    return BPETokenizer.train("Answer briefly. A cat. Say it twice. And this? " * 20, 300)


def test_render_parse_round_trip_with_media_placeholders():
    text = render(CHAT)
    assert text.startswith("<|im_start|>system\nAnswer briefly.<|im_end|>\n")
    assert "<|im_start|>user\n<|image|>And this?<|audio|><|im_end|>\n" in text
    assert parse(text) == CHAT
    assert render(CHAT[:2], add_generation_prompt=True).endswith("<|im_start|>assistant\n")


def test_loss_mask_covers_assistant_replies_and_their_end_token_only(tok):
    ids, labels = encode_chat(tok, CHAT)
    assert len(ids) == len(labels)
    learned = [i for i, lab in zip(ids, labels, strict=True) if lab != IGNORE]
    assert tok.decode(learned) == "A cat.<|im_end|>A cat. A cat.<|im_end|>"
    assert all(lab in (IGNORE, i) for i, lab in zip(ids, labels, strict=True))


def test_generation_prompt_matches_training_tokens(tok):
    full, _ = encode_chat(tok, CHAT[:3])
    prompt, _ = encode_chat(tok, CHAT[:2], add_generation_prompt=True)
    assert full[:len(prompt)] == prompt
    assert tok.encode(render(CHAT[:3])) == full


def test_chat_batches_shift_labels_and_mask_padding(tok):
    data = ChatData(tok, "task:ifeval-mini", seed=0)
    x, y = data.get_batch("train", 4, 64)
    assert x.shape == y.shape and x.shape[0] == 4
    pad = tok.special["<|pad|>"]
    assert (y[x == pad] == IGNORE).all()
    row = [t for t in y[0].tolist() if t != IGNORE]
    assert row[-1] == tok.special["<|im_end|>"]


@pytest.mark.parametrize("kind", ifeval_mini.KINDS)
def test_ifeval_mini_scorer_checks_the_rule(kind):
    item = ifeval_mini.make_item(random.Random(3), kind)
    assert ifeval_mini.score(item["answer"], item) == 1.0
    assert ifeval_mini.score(f" {item['answer']}\n", item) == 1.0
    assert ifeval_mini.score(item["answer"] + " extra", item) == 0.0
    if kind != "capitals":
        assert ifeval_mini.score(item["answer"].upper(), item) == 0.0


def test_ifeval_mini_eval_items_are_fixed_and_cover_every_kind():
    a, b = ifeval_mini.eval_items(12), ifeval_mini.eval_items(12)
    assert a == b and {item["kind"] for item in a} == set(ifeval_mini.KINDS)
