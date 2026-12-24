"""Reference tests for the byte-pair-encoding (BPE) tokenizer."""

import random

import pytest

from omni.tokenizers.bpe import SPECIAL_TOKENS, BPETokenizer, train_bpe

GOLDEN_TEXT = "aaabdaaabac " * 900  # about 10.8 KB


def test_golden_merges_match_the_hand_calculation():
    """Worked by hand in section 3: aa, then ab (wins the tie with Za as the smaller pair), then ZY."""
    merges = train_bpe(GOLDEN_TEXT, 3)
    assert merges == [(97, 97), (97, 98), (256, 257)]


@pytest.fixture(scope="module")
def tok():
    """A small tokenizer trained on mixed text."""
    text = ("The quick brown fox jumps over the lazy dog. " * 50
            + "Café crème brûlée, naïve façade. " * 20 + "机器学习很有趣。" * 20 + "🙂👋🏽 " * 20)
    return BPETokenizer.train(text, vocab_size=256 + 120 + len(SPECIAL_TOKENS))


@pytest.mark.parametrize("text", [
    "plain ASCII text, with punctuation!",
    "accents: déjà vu, señor, Ångström",
    "中文和日本語のテキスト",
    "emoji 👩‍👩‍👧 and flags 🇻🇳",
    "",
    "   leading and trailing spaces   ",
])
def test_round_trip_is_exact(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_round_trip_on_random_bytes(tok):
    rng = random.Random(0)
    for _ in range(20):
        text = bytes(rng.randrange(256) for _ in range(200)).decode("utf-8", errors="replace")
        assert tok.decode(tok.encode(text)) == text


@pytest.mark.parametrize("special", SPECIAL_TOKENS)
def test_special_tokens_are_never_split(tok, special):
    ids = tok.encode(f"before{special}after")
    assert tok.special[special] in ids
    assert tok.decode(ids) == f"before{special}after"


def test_required_special_tokens_exist():
    for name in ["<|bos|>", "<|eos|>", "<|image|>", "<|audio|>", "<|video|>",
                 "<|im_start|>", "<|im_end|>"]:
        assert name in SPECIAL_TOKENS


def test_save_and_load_round_trip(tok, tmp_path):
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    sample = "The quick brown fox, déjà vu 机器学习 <|eos|>"
    assert loaded.encode(sample) == tok.encode(sample)
    assert loaded.vocab_size == tok.vocab_size


def test_vocab_size_counts_bytes_merges_and_specials(tok):
    assert tok.vocab_size == 256 + len(tok.merges) + len(SPECIAL_TOKENS)
    assert max(tok.encode("<|video|>")) == tok.vocab_size - 1


def test_unknown_ids_decode_to_the_replacement_character(tok):
    assert tok.decode([104, tok.vocab_size + 5, 105]) == "h\ufffdi"
