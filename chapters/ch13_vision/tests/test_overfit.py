"""Overfit test: the vision-language model memorizes 4 image-question-answer triples."""

import torch

from omni.data.multimodal.collate import build_example, collate, to_images
from omni.data.multimodal.image_text import make_scene
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.tokenizers.bpe import BPETokenizer
from omni.vision.vit import ViT
from omni.vision.vlm import ImageConnector, MultimodalLM, answer


def test_vlm_memorizes_four_triples():
    torch.manual_seed(0)
    scenes = [make_scene(i) for i in range(4)]
    triples = [(s["image"], s["qa"][0]["q"], s["qa"][-1]["a"] + " " + s["qa"][0]["a"])
               for s in scenes]  # answers that differ per image
    tok = BPETokenizer.train(" ".join(q + " " + a for _, q, a in triples) * 20, vocab_size=280)
    lm = ModernGPT(ModernConfig(vocab_size=tok.vocab_size, seq_len=64, d_model=64, n_layers=2,
                                n_heads=4))
    connector = ImageConnector(ViT(64, 16, 32, 1, 2), 64)
    model = MultimodalLM(lm, {"image": connector}, {"image": tok.special["<|image|>"]})
    examples = [build_example(tok, f"<|image|>{q}", " " + a, {"<|image|>": connector.n_tokens})
                for _, q, a in triples]
    ids, labels, _ = collate(examples, tok.special["<|pad|>"])
    images = to_images([img for img, _, _ in triples], 64)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(400):
        loss = model({"input_ids": ids, "image": images}, labels)[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < 0.05
    for (_, q, a), image in zip(triples, images.split(1), strict=True):
        assert answer(model, tok, {"image": image}, f"<|image|>{q}") == a
