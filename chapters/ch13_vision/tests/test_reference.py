"""Reference checks for Chapter 13: patches, the encoder, compression, placeholders and SigLIP."""

import builtins
import math

import numpy as np
import pytest
import torch

from omni.data.multimodal.collate import IGNORE, build_example, collate
from omni.data.multimodal.image_text import CELLS, NUMBERS, make_scene, read_png, write_png
from omni.tokenizers.bpe import BPETokenizer
from omni.vision.compress import pixel_shuffle
from omni.vision.patch import patchify, tile_grid, unpatchify, visual_tokens
from omni.vision.reused_siglip import SiglipVisionTower
from omni.vision.vit import ViT, pool


@pytest.mark.parametrize(("size", "patch", "channels"), [(64, 8, 3), (32, 16, 3), (12, 4, 1)])
def test_patchify_round_trip_is_exact(size, patch, channels):
    images = torch.randn(2, channels, size, size)
    patches = patchify(images, patch)
    assert patches.shape == (2, (size // patch) ** 2, patch * patch * channels)
    assert torch.equal(unpatchify(patches, patch, size, size, channels), images)


def test_patch_order_matches_the_hand_example():
    tiny = torch.arange(16.0).reshape(1, 1, 4, 4)
    assert patchify(tiny, 2)[0].tolist() == [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13],
                                             [10, 11, 14, 15]]


def test_vit_shapes_and_pooling():
    vit = ViT(image_size=32, patch_size=8, width=48, layers=2, heads=4)
    features = vit(torch.randn(3, 3, 32, 32))
    assert features.shape == (3, 1 + 16, 48)
    assert vit.patch_features(torch.randn(3, 3, 32, 32)).shape == (3, 16, 48)
    assert torch.equal(pool(features, "cls"), features[:, 0])
    assert torch.allclose(pool(features, "mean"), features[:, 1:].mean(1))


def test_vit_attention_sees_every_patch():
    """No causal mask: changing the last patch changes the first patch's output."""
    torch.manual_seed(0)
    vit = ViT(image_size=16, patch_size=8, width=16, layers=1, heads=2)
    images = torch.randn(1, 3, 16, 16)
    changed = images.clone()
    changed[..., 8:, 8:] += 1.0  # the last patch only
    assert not torch.allclose(vit.patch_features(images)[0, 0], vit.patch_features(changed)[0, 0])


def test_pixel_shuffle_matches_a_loop_reference():
    torch.manual_seed(0)
    x = torch.randn(2, 36, 5)  # a 6 x 6 grid
    g, f = 6, 2
    rows = []
    for R in range(g // f):
        for C in range(g // f):
            rows.append(torch.cat([x[:, (R * f + dr) * g + (C * f + dc)]
                                   for dr in range(f) for dc in range(f)], dim=-1))
    assert torch.equal(pixel_shuffle(x, 2), torch.stack(rows, dim=1))


def test_visual_token_counts_and_tiles():
    assert visual_tokens(224, 16) == 196 and visual_tokens(224, 16, 2) == 49
    assert visual_tokens(64, 8, 2) == 16
    assert tile_grid(448, 448, 448) == (1, 1)
    assert tile_grid(1600, 900, 448) == (2, 1)
    assert tile_grid(900, 1600, 448) == (1, 2)
    assert tile_grid(2000, 500, 448, max_tiles=6) == (4, 1)


@pytest.fixture(scope="module")
def tok():
    """A small tokenizer trained on scene text."""
    text = " ".join(s["caption"] + " " + " ".join(q["q"] + " " + q["a"] for q in s["qa"])
                    for s in (make_scene(i) for i in range(200)))
    return BPETokenizer.train(text, vocab_size=300)


def test_placeholder_expands_to_one_slot_per_visual_token(tok):
    ids, labels = build_example(tok, "<|image|>how many shapes are there?", " two",
                                {"<|image|>": 7})
    image_id = tok.special["<|image|>"]
    assert ids.count(image_id) == 7 and ids[:7] == [image_id] * 7
    answer = tok.encode(" two") + [tok.special["<|eos|>"]]
    learned = [t for t in labels if t != IGNORE]
    assert learned == answer  # only the answer and <|eos|> carry a loss
    assert len(ids) == len(labels)


def test_collate_pads_and_masks(tok):
    a = build_example(tok, "<|image|>a?", " one", {"<|image|>": 2})
    b = build_example(tok, "<|image|>how many shapes are there?", " three", {"<|image|>": 2})
    ids, labels, mask = collate([a, b], tok.special["<|pad|>"])
    assert ids.shape == labels.shape == mask.shape == (2, max(len(a[0]), len(b[0])))
    assert mask[0].sum() == len(a[0]) and mask[1].all()
    assert (labels[0, len(a[1]):] == IGNORE).all()


def test_png_round_trip_without_pillow(tmp_path, monkeypatch):
    pixels = make_scene(3)["image"]
    write_png(tmp_path / "x.png", pixels)
    real_import = builtins.__import__

    def no_pillow(name, *args, **kwargs):
        """Pretend Pillow is not installed."""
        if name.startswith("PIL"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pillow)
    assert np.array_equal(read_png(tmp_path / "x.png"), pixels)


def test_png_filters_are_undone():
    """Rows saved with each of the five filters decode to the same pixels."""
    from omni.data.multimodal.image_text import unfilter

    rng = np.random.default_rng(0)
    up, line = rng.integers(0, 256, 12), rng.integers(0, 256, 12)

    def paeth(a, b, c):
        """The Paeth predictor."""
        p = a + b - c
        return a if abs(p - a) <= abs(p - b) and abs(p - a) <= abs(p - c) else (
            b if abs(p - b) <= abs(p - c) else c)

    for kind in range(5):
        encoded = []
        for i, x in enumerate(line):
            a, c = (line[i - 3], up[i - 3]) if i >= 3 else (0, 0)
            guess = [0, a, up[i], (a + up[i]) // 2, paeth(a, up[i], c)][kind]
            encoded.append((x - guess) % 256)
        assert np.array_equal(unfilter(kind, np.array(encoded), up), line)


def test_scene_answers_match_the_scene():
    for seed in range(50):
        scene = make_scene(seed)
        parts = scene["caption"].split(" and ")
        qa = {q["q"]: q["a"] for q in scene["qa"]}
        assert qa["how many shapes are there?"] == NUMBERS[len(parts)]
        for q, a in qa.items():
            if q.startswith("what shape is at the "):
                place = q.removeprefix("what shape is at the ").rstrip("?")
                assert place in CELLS
                match = [p for p in parts if p.endswith(f"at the {place}")]
                assert a == (match[0].split()[2] if match else "nothing")


def test_siglip_tower_matches_transformers():
    """Same weights, same numbers as the reference SiglipVisionModel (small random config)."""
    transformers = pytest.importorskip("transformers")
    config = transformers.SiglipVisionConfig(hidden_size=32, intermediate_size=64,
                                             num_hidden_layers=2, num_attention_heads=4,
                                             image_size=32, patch_size=8)
    torch.manual_seed(0)
    reference = transformers.SiglipVisionModel(config).eval()
    ours = SiglipVisionTower(image_size=32, patch_size=8, width=32, layers=2, heads=4, hidden=64)
    state = {k.removeprefix("vision_model."): v for k, v in reference.state_dict().items()}
    state = {k: v for k, v in state.items() if not k.startswith("head.")}  # the pooling head
    ours.load_state_dict(state)
    images = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = reference(pixel_values=images).last_hidden_state
        assert torch.allclose(ours.patch_features(images), expected, atol=1e-5)


@pytest.mark.net
def test_reused_siglip2_gives_768_wide_features_for_196_patches():
    from omni.vision.reused_siglip import load_siglip2

    tower = load_siglip2()
    with torch.no_grad():
        out = tower.patch_features(torch.zeros(1, 3, 64, 64))  # resized to 224 inside
    assert out.shape == (1, 196, 768) and math.isfinite(out.abs().sum().item())
