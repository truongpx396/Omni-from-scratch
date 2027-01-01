# GENERATED from chapters/ch16_tokenizers_vq_codec/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch16_tokenizers_vq_codec (see its README for the explanation)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.core.device import DEVICE


class VectorQuantizer(nn.Module):
    """Snap vectors to the nearest of n_codes codebook entries (EMA updates, straight-through)."""

    def __init__(self, n_codes, dim, decay=0.99, beta=0.25, dead_below=0.1):
        super().__init__()
        self.decay, self.beta, self.dead_below = decay, beta, dead_below
        self.register_buffer("codebook", torch.randn(n_codes, dim) * 0.1)
        self.register_buffer("count", torch.ones(n_codes))  # EMA of how often each entry is picked
        self.register_buffer("total", self.codebook.clone())  # EMA of the vectors that picked it
        self.register_buffer("ready", torch.tensor(False))

    def nearest(self, flat):
        """Index of the closest codebook entry for each row of flat (squared distance)."""
        distance = (flat ** 2).sum(1, keepdim=True) - 2 * flat @ self.codebook.T \
            + (self.codebook ** 2).sum(1)
        return distance.argmin(1)

    def forward(self, z):
        """z (..., dim) -> (quantized z, codes (...), commitment loss)."""
        flat = z.reshape(-1, z.shape[-1])
        if self.training and not self.ready:  # start from real inputs, not random vectors
            self.codebook.copy_(flat[torch.randint(len(flat), (len(self.codebook),))].detach())
            self.total.copy_(self.codebook)
            self.ready.fill_(True)
        codes = self.nearest(flat)
        quantized = self.codebook[codes]
        if self.training:
            self.ema_update(flat.detach(), codes)
        loss = self.beta * F.mse_loss(flat, quantized.detach())
        quantized = flat + (quantized - flat).detach()  # straight-through: gradient skips the snap
        return quantized.view_as(z), codes.view(z.shape[:-1]), loss


@torch.no_grad()
def ema_update(self, flat, codes):
    """Move each entry toward the mean of its vectors; restart entries that are almost unused."""
    onehot = F.one_hot(codes, len(self.codebook)).type_as(flat)
    self.count.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
    self.total.mul_(self.decay).add_(onehot.T @ flat, alpha=1 - self.decay)
    self.codebook.copy_(self.total / self.count.clamp(min=1e-5)[:, None])
    dead = self.count < self.dead_below
    if dead.any():
        fresh = flat[torch.randint(len(flat), (int(dead.sum()),), device=flat.device)]
        self.codebook[dead], self.total[dead], self.count[dead] = fresh, fresh, 1.0


VectorQuantizer.ema_update = ema_update


def codebook_usage(codes, n_codes):
    """(share of entries used at least once, perplexity): how much of the codebook is alive."""
    counts = torch.bincount(codes.flatten(), minlength=n_codes).float()
    p = counts / counts.sum()
    perplexity = torch.exp(-(p[p > 0] * p[p > 0].log()).sum())
    return (counts > 0).float().mean().item(), perplexity.item()


class ImageVQVAE(nn.Module):
    """Convolutional encoder, vector quantizer, convolutional decoder: an image <-> a code grid."""

    def __init__(self, n_codes=512, dim=32, width=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 4, 2, 1), nn.ReLU(), nn.Conv2d(width, 2 * width, 4, 2, 1),
            nn.ReLU(), nn.Conv2d(2 * width, dim, 1))
        self.vq = VectorQuantizer(n_codes, dim)
        self.decoder = nn.Sequential(
            nn.Conv2d(dim, 2 * width, 3, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(2 * width, width, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(width, 3, 4, 2, 1), nn.Tanh())

    def encode(self, images):
        """(B, 3, H, W) in [-1, 1] -> (quantized (B, H/4, W/4, dim), codes (B, H/4, W/4), loss)."""
        return self.vq(self.encoder(images).permute(0, 2, 3, 1))

    def decode(self, codes):
        """(B, h, w) codes -> (B, 3, 4h, 4w) images."""
        return self.decoder(self.vq.codebook[codes].permute(0, 3, 1, 2))

    def forward(self, images, targets=None):
        """Reconstruct images; the loss is reconstruction error plus commitment."""
        quantized, _, commitment = self.encode(images)
        recon = self.decoder(quantized.permute(0, 3, 1, 2))
        loss = None if targets is None else F.mse_loss(recon, targets) + commitment
        return recon, loss


class SceneImages:
    """Batches of Chapter 13's shape scenes for Chapter 05's loop: (images, images)."""

    def __init__(self, size=64, seed=0):
        import random
        self.size, self.rng, self.meta = size, random.Random(seed), {}

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """Fresh scenes for training; a fixed set for validation."""
        from omni.data.multimodal.collate import to_images
        from omni.data.multimodal.image_text import make_scene

        seeds = ([self.rng.randrange(10**6) for _ in range(batch_size)] if split == "train"
                 else [10**6 + i for i in range(batch_size)])
        images = to_images([make_scene(s, self.size)["image"] for s in seeds], self.size)
        return images.to(device), images.to(device)


def train_vq_image(cfg, resume=None, hooks=None, device=DEVICE):
    """Train an image VQ-VAE on shape scenes; return (model, summary)."""
    from omni.core.logging import make_run_dir
    from omni.core.seed import seed_everything
    from omni.train.loop import train

    seed_everything(cfg.run.seed)
    model = ImageVQVAE(cfg.codec.codebook_size, cfg.codec.dim, cfg.codec.width)
    data = SceneImages(cfg.vision.image_size, cfg.run.seed)
    return model, train(model, data, cfg, hooks, make_run_dir(cfg), resume, device)
