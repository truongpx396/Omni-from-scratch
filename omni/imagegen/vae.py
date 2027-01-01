# GENERATED from chapters/ch19_imagegen/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch19_imagegen (see its README for the explanation)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyVAE(nn.Module):
    """64 x 64 x 3 images <-> 8 x 8 x z latents (three halvings each way)."""

    def __init__(self, width=32, z=4, kl_weight=1e-3):
        super().__init__()
        self.kl_weight = kl_weight
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 4, 2, 1), nn.SiLU(), nn.Conv2d(width, 2 * width, 4, 2, 1),
            nn.SiLU(), nn.Conv2d(2 * width, 2 * width, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(2 * width, 2 * z, 1))
        self.decoder = nn.Sequential(
            nn.Conv2d(z, 2 * width, 3, padding=1), nn.SiLU(),
            nn.ConvTranspose2d(2 * width, 2 * width, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(2 * width, width, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(width, 3, 4, 2, 1), nn.Tanh())

    def encode(self, images):
        """(B, 3, 64, 64) -> (mean, log-variance), each (B, z, 8, 8)."""
        return self.encoder(images).chunk(2, dim=1)

    def decode(self, latents):
        """(B, z, 8, 8) -> (B, 3, 64, 64) in [-1, 1]."""
        return self.decoder(latents)

    def forward(self, images, targets=None):
        """Reconstruct from a sampled latent; loss = reconstruction + kl_weight * KL."""
        mean, logvar = self.encode(images)
        recon = self.decode(mean + torch.randn_like(mean) * (0.5 * logvar).exp())
        if targets is None:
            return recon, None
        kl = 0.5 * (mean ** 2 + logvar.exp() - 1 - logvar).mean()
        return recon, F.mse_loss(recon, targets) + self.kl_weight * kl
