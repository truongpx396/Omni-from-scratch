"""Reference checks for Chapter 19: VAE shapes, flow matching, guidance, codes and the metric."""

import numpy as np
import pytest
import torch

from omni.data.multimodal.image_text import make_scene
from omni.imagegen.ar_head import CaptionedCodes, generate_codes
from omni.imagegen.faithfulness import cell_colors, faithfulness, wanted_colors
from omni.imagegen.flow_head import CaptionToImage, FlowHead, combined_loss
from omni.imagegen.sampler import euler_sample, flow_loss, guided
from omni.imagegen.vae import TinyVAE
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.tokenizers.bpe import BPETokenizer
from omni.tokenizers.vq import ImageVQVAE


def test_tiny_vae_maps_64x64_images_to_8x8x4_latents_and_back():
    vae = TinyVAE()
    mean, logvar = vae.encode(torch.randn(2, 3, 64, 64))
    assert mean.shape == logvar.shape == (2, 4, 8, 8)
    assert vae.decode(mean).shape == (2, 3, 64, 64)
    recon, loss = vae(torch.rand(2, 3, 64, 64) * 2 - 1, torch.zeros(2, 3, 64, 64))
    assert recon.shape == (2, 3, 64, 64) and loss.item() > 0


def test_flow_matching_learns_a_2d_toy_and_euler_recovers_its_modes():
    torch.manual_seed(0)
    modes = torch.tensor([[2.0, 0.0], [-2.0, 0.0]])
    net = torch.nn.Sequential(torch.nn.Linear(3, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2))
    velocity = lambda x, t: net(torch.cat([x, t[:, None]], 1))  # noqa: E731
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    losses = []
    for _ in range(600):
        loss = flow_loss(velocity, modes[torch.randint(0, 2, (256,))] + 0.05 * torch.randn(256, 2))
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
    assert np.mean(losses[-50:]) < np.mean(losses[:50])
    x = euler_sample(velocity, (500, 2), 40, torch.Generator().manual_seed(1))
    near = torch.cdist(x, modes).min(dim=1).values < 0.6
    assert near.float().mean() > 0.8
    assert (x[near][:, 0] > 0).float().mean().item() == pytest.approx(0.5, abs=0.15)


def test_classifier_free_guidance_formula():
    cond, none = torch.tensor([3.0, 1.0]), torch.tensor([1.0, 1.0])
    assert torch.equal(guided(cond, none, 1.0), cond)
    assert torch.equal(guided(cond, none, 0.0), none)
    assert torch.equal(guided(cond, none, 3.0), torch.tensor([7.0, 1.0]))


def test_combined_lm_and_flow_loss_weighting():
    assert combined_loss(torch.tensor(2.0), torch.tensor(1.0), 0.25).item() == 1.5
    tok = BPETokenizer.train("a red circle at the top left " * 20, 270)
    lm = ModernGPT(ModernConfig(vocab_size=tok.vocab_size, seq_len=32, d_model=32, n_layers=1,
                                n_heads=4))
    model = CaptionToImage(lm, FlowHead(d=32, layers=1), TinyVAE(width=8), lm_weight=0.0)
    ids = torch.tensor([tok.encode("a red circle at the top left")])
    batch = {"input_ids": ids, "latents": torch.randn(1, 64, 4)}
    assert model(batch, ids)[1].item() > 0
    assert not any(p.requires_grad for p in model.vae.parameters())


def test_autoregressive_generation_gives_valid_vq_indices():
    torch.manual_seed(0)
    tok = BPETokenizer.train("a red circle at the top left " * 20, 270)
    vq = ImageVQVAE(16, 8, 8).eval()
    data = CaptionedCodes(tok, vq)
    lm = ModernGPT(ModernConfig(vocab_size=tok.vocab_size + 16, seq_len=300, d_model=32,
                                n_layers=1, n_heads=4))
    codes = generate_codes(lm, data.prompt("a red circle at the top left"), 20, data.offset, 16,
                           temperature=1.0, generator=torch.Generator().manual_seed(0))
    assert len(codes) == 20 and all(0 <= c < 16 for c in codes)
    x, y = data.get_batch("train", 2)
    learned = y[y != -100]
    assert len(learned) == 2 * 256 and (learned >= data.offset).all()


def test_faithfulness_on_real_scenes_and_a_blank_image():
    scene = make_scene(10**7)
    assert faithfulness(scene["image"], scene["caption"]) == 1.0
    assert cell_colors(np.full((64, 64, 3), 245)) == [None] * 4
    want = wanted_colors("a red circle at the top left and a blue square at the bottom right")
    assert want == ["red", None, None, "blue"]
