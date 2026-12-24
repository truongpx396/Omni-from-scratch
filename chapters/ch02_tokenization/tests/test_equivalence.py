"""Equivalence test: fast incremental training learns the same merges as the naive version."""

from pathlib import Path

from omni.tokenizers.bpe import train_bpe

CORPUS = (Path(__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8")


def test_fast_training_equals_naive_training(chapter):
    naive = chapter["train_bpe_naive"](CORPUS, 150)
    fast = train_bpe(CORPUS, 150)
    assert fast == naive
    assert len(fast) == 150


def test_encoding_uses_the_merges(chapter):
    tok = chapter["tok"]
    assert len(tok.encode("the the the")) < len(b"the the the")
