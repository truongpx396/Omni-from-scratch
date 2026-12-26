"""Shared pieces for Chapter 20's tests: a tiny config, tokenizer and Thinker."""

import pytest
import torch

from omni.core.config import Config
from omni.data.multimodal.audio_text import batch_features, synthetic
from omni.data.multimodal.collate import build_example, collate, to_images
from omni.data.multimodal.image_text import make_scene
from omni.omni_model.assemble import assemble, omni_corpus
from omni.tokenizers.bpe import BPETokenizer


def tiny_config():
    """A small omni config: every encoder from scratch, one layer each."""
    cfg = Config()
    m, v, a = cfg.model, cfg.vision, cfg.audio
    m.arch, m.d_model, m.n_layers, m.n_heads, m.pos = "gpt_modern", 64, 1, 4, "rope"
    v.encoder, v.image_size, v.patch_size, v.width, v.layers, v.heads = "scratch", 32, 8, 32, 1, 2
    v.token_compress, v.freeze_encoder = "pixel_shuffle_2x2", False
    a.encoder, a.width, a.layers, a.heads, a.window_seconds = "scratch", 32, 1, 2, 4.0
    a.freeze_encoder = False
    cfg.video.fps, cfg.video.max_frames = 2.0, 8
    return cfg


@pytest.fixture(scope="module")
def parts():
    """(config, tokenizer, Thinker)."""
    cfg = tiny_config()
    tok = BPETokenizer.train(omni_corpus(count=60), 320)
    torch.manual_seed(0)
    return cfg, tok, assemble(cfg, tok)


def _mixed_batch(cfg, tok, thinker):
    """Four rows: text only, an image question, a spoken command, a two-frame clip."""
    image = to_images([make_scene(1)["image"]], cfg.vision.image_size)
    mel = batch_features([synthetic("synthetic:commands", 1)["audio"]], 4.0)[0]
    video = torch.stack([image] * 2, dim=1)
    c = thinker.connectors
    rows = [build_example(tok, "say hi", " hi", {}),
            build_example(tok, "<|image|>how many shapes are there?", " one",
                          {"<|image|>": c["image"].n_tokens}),
            build_example(tok, "<|audio|>transcribe:", " yes",
                          {"<|audio|>": c["audio"].n_tokens_for(mel)}),
            build_example(tok, "<|video|>what shape?", " circle",
                          {"<|video|>": c["video"].n_tokens_for(video)})]
    ids, labels, _ = collate(rows, tok.special["<|pad|>"])
    return {"input_ids": ids, "image": image, "audio": mel, "video": video}, labels


@pytest.fixture
def mixed_batch():
    """The four-row mixed batch builder."""
    return _mixed_batch


@pytest.fixture(scope="module")
def conversations():
    """One conversation of every kind, with its raw media."""
    import random

    from omni.omni_model.posttrain import make_conversation
    rng = random.Random(0)
    return [make_conversation(kind, rng) for kind in ("image", "spoken", "video", "text", "safety")]
