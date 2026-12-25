"""The multimodal model puts each image's vectors exactly into its own placeholder slots."""

import torch

from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.vision.vit import ViT
from omni.vision.vlm import ImageConnector, MultimodalLM


def tiny_model(seed=0):
    """A tiny MultimodalLM: token id 5 is the image placeholder."""
    torch.manual_seed(seed)
    lm = ModernGPT(ModernConfig(vocab_size=32, seq_len=64, d_model=32, n_layers=1, n_heads=4))
    connector = ImageConnector(ViT(16, 8, 16, 1, 2), 32, compress="pixel_shuffle_2x2")
    return MultimodalLM(lm, {"image": connector}, {"image": 5}).eval()


def test_text_only_input_equals_the_plain_language_model():
    model = tiny_model()
    ids = torch.randint(6, 32, (2, 10))
    assert torch.equal(model({"input_ids": ids})[0], model.lm(ids)[0])


def test_image_vectors_land_in_their_own_slots():
    model = tiny_model()
    images = torch.randn(2, 3, 16, 16)
    ids = torch.tensor([[7, 5, 8, 9], [5, 7, 8, 9]])  # one slot (1 token per image) each
    assert model.connectors["image"].n_tokens == 1
    x = model.embed(ids, {"image": images})
    vectors = model.connectors["image"](images)
    assert torch.equal(x[0, 1], vectors[0, 0]) and torch.equal(x[1, 0], vectors[1, 0])
    assert torch.equal(x[0, 0], model.lm.tok_emb.weight[7])


def test_cached_decoding_matches_a_full_pass():
    model = tiny_model()
    images = torch.randn(1, 3, 16, 16)
    ids = torch.tensor([[5, 7, 8, 9, 10]])
    full = model({"input_ids": ids, "image": images})[0]
    cache = model.lm.new_cache()
    first = model({"input_ids": ids[:, :3], "image": images}, cache=cache)[0]
    rest = model.lm(ids[:, 3:], cache=cache)[0]
    assert torch.allclose(torch.cat([first, rest], dim=1), full, atol=1e-5)
