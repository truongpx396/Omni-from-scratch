"""Overfit tests for Chapter 19: the VAE memorizes four scenes; the code model, two code grids."""

import torch

from omni.data.multimodal.collate import to_images
from omni.data.multimodal.image_text import make_scene
from omni.imagegen.ar_head import generate_codes
from omni.imagegen.vae import TinyVAE
from omni.nn.modern.model import ModernConfig, ModernGPT


def test_vae_reconstructs_four_scenes():
    torch.manual_seed(0)
    images = to_images([make_scene(s)["image"] for s in range(4)], 64)
    vae = TinyVAE()
    opt = torch.optim.Adam(vae.parameters(), lr=2e-3)
    for _ in range(300):
        loss = vae(images, images)[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < 0.01


def test_code_model_memorizes_two_code_grids():
    torch.manual_seed(0)
    prompts, codes = [[1, 2, 9], [3, 4, 9]], torch.randint(0, 8, (2, 16))
    lm = ModernGPT(ModernConfig(vocab_size=18, seq_len=32, d_model=48, n_layers=2, n_heads=4))
    seqs = torch.cat([torch.tensor(prompts), codes + 10], dim=1)
    labels = torch.cat([torch.full((2, 2), -100), seqs[:, 3:]], dim=1)
    opt = torch.optim.Adam(lm.parameters(), lr=3e-3)
    for _ in range(200):
        loss = lm(seqs[:, :-1], labels)[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    lm.eval()
    for prompt, row in zip(prompts, codes, strict=True):
        assert generate_codes(lm, prompt, 16, 10, 8, temperature=0) == row.tolist()
