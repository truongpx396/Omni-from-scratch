"""Overfit test for tokenizers: with enough merges, a tiny text collapses to one token per chunk."""

import re

from omni.tokenizers.bpe import SPECIAL_TOKENS, SPLIT_PATTERN, BPETokenizer


def test_tiny_text_collapses_to_one_token_per_chunk():
    text = "the cat sat on the mat"
    chunks = re.findall(SPLIT_PATTERN, text)
    tok = BPETokenizer.train(text, vocab_size=256 + 40 + len(SPECIAL_TOKENS))
    assert len(tok.encode(text)) == len(chunks)  # every chunk became a single learned token
    assert tok.decode(tok.encode(text)) == text
