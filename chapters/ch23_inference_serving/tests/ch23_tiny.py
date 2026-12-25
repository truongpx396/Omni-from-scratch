"""Small random models shared by Chapter 23's tests."""

import torch

from omni.audio.talker import Talker, ThinkerTalker
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.tokenizers.bpe import BPETokenizer
from omni.tokenizers.codec_scratch import SpeechCodec


def tokenizer():
    """A tokenizer trained on a little text."""
    return BPETokenizer.train("hello there, how are you? stop go left right up down " * 10, 300)


def text_model(vocab, layers=2):
    """A random modern model with rotary positions and grouped-query attention."""
    torch.manual_seed(0)
    return ModernGPT(ModernConfig(vocab_size=vocab, seq_len=128, d_model=32, n_layers=layers,
                                  n_heads=4, n_kv_heads=2)).eval()


def speaking_model(tok):
    """A random Thinker–Talker with a tiny codec attached, as `omni chat --speak` loads it."""
    torch.manual_seed(0)
    model = ThinkerTalker(text_model(tok.vocab_size), Talker(32, 2, 16, 32, 1, 4),
                          tok.special["<|pad|>"], 6).eval()
    model.codec = SpeechCodec(width=8, dim=16, n_codebooks=2, n_codes=16).eval()
    return model
