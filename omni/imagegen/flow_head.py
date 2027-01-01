# GENERATED from chapters/ch19_imagegen/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch19_imagegen (see its README for the explanation)."""

import math
import random

import torch
import torch.nn as nn

from omni.core.device import DEVICE
from omni.imagegen.sampler import flow_loss


def hidden_states(lm, ids):
    """The language model's last hidden states (B, T, d): its forward pass without the head."""
    x = lm.tok_emb(ids)
    for block in lm.blocks:
        x = block(x)[0]
    return lm.norm(x)


def time_features(t, dim=64):
    """Sine and cosine features of times t (B,) in [0, 1]: (B, dim)."""
    freqs = torch.exp(-math.log(1000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    angles = 1000 * t[:, None] * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class FlowHead(nn.Module):
    """Predicts the velocity of noisy latents (B, N, z), given time and caption states (B, T, d)."""

    def __init__(self, d=128, z=4, n_latents=64, layers=4, heads=4):
        super().__init__()
        self.inp, self.out = nn.Linear(z, d), nn.Linear(d, z)
        self.pos = nn.Parameter(torch.randn(n_latents, d) * 0.02)
        self.time = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.pool, self.null = nn.Linear(d, d), nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, xt, t, cond):
        """Velocity (B, N, z) for latents xt at times t, attending to cond."""
        h = self.inp(xt) + self.pos + self.time(time_features(t))[:, None]
        h = h + self.pool(cond.mean(dim=1))[:, None]
        return self.out(self.body(torch.cat([cond, h], dim=1))[:, cond.shape[1]:])


def combined_loss(lm_loss, image_loss, lm_weight=0.0):
    """The training loss of a model that writes text and draws: image loss + weight * LM loss."""
    return image_loss + lm_weight * lm_loss


class CaptionToImage(nn.Module):
    """A backbone, a flow head and a frozen VAE; forward returns (None, combined loss)."""

    def __init__(self, lm, head, vae, scale=1.0, drop_caption=0.1, lm_weight=0.0):
        super().__init__()
        self.lm, self.head, self.drop, self.lm_weight = lm, head, drop_caption, lm_weight
        self.vae = vae.eval().requires_grad_(False)  # saved with the model, never trained here
        self.register_buffer("scale", torch.tensor(float(scale)))  # the latents' spread

    def condition(self, ids, drop=None):
        """Caption states (B, T, d); rows where drop is True get the learned no-caption vector."""
        cond = hidden_states(self.lm, ids)
        if drop is None:
            return cond
        return torch.where(drop[:, None, None], self.head.null.expand_as(cond), cond)

    def forward(self, batch, targets=None):
        """batch: caption "input_ids" (B, T), "latents" (B, N, z); targets: caption labels."""
        drop = torch.rand(len(batch["input_ids"]), device=batch["latents"].device) < self.drop
        cond = self.condition(batch["input_ids"], drop)
        image = flow_loss(self.head, batch["latents"], cond)
        text = self.lm(batch["input_ids"], targets)[1] if targets is not None else image * 0
        return None, combined_loss(text, image, self.lm_weight)


class CaptionedLatents:
    """Batches for CaptionToImage: ({"input_ids", "latents"}, caption labels)."""

    def __init__(self, tok, vae, scale=None, seed=0):
        from omni.data.multimodal.collate import to_images
        from omni.data.multimodal.image_text import make_scene
        self.tok, self.vae, self.to_images, self.make_scene = tok, vae, to_images, make_scene
        self.rng = random.Random(seed)
        self.scale = scale or self.latents([10**6 + i for i in range(256)], 1.0)[1].std().item()

    def latents(self, seeds, scale=None):
        """(scenes, latents (B, 64, z) divided by scale) for some scene seeds."""
        scenes = [self.make_scene(s) for s in seeds]
        device = next(self.vae.parameters()).device  # the VAE moves with the model it belongs to
        with torch.no_grad():
            mean = self.vae.encode(self.to_images([s["image"] for s in scenes], 64).to(device))[0]
        return scenes, mean.flatten(2).transpose(1, 2).cpu() / (scale or self.scale)

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """Fresh scenes for training, a fixed set for validation."""
        seeds = ([self.rng.randrange(10**6) for _ in range(batch_size)] if split == "train"
                 else [10**6 + i for i in range(batch_size)])
        scenes, latents = self.latents(seeds)
        ids = [self.tok.encode(s["caption"]) for s in scenes]
        x = torch.full((len(ids), max(map(len, ids))), self.tok.special["<|pad|>"])
        for row, r in enumerate(ids):
            x[row, :len(r)] = torch.tensor(r)
        y = torch.where(x == self.tok.special["<|pad|>"], -100, x).roll(-1, dims=1)
        y[:, -1] = -100
        return {"input_ids": x.to(device), "latents": latents.to(device)}, y.to(device)


def train_imagegen(cfg, resume=None, hooks=None, device=DEVICE):
    """VAE, then backbone + flow head, from a config; returns (model, tokenizer, summary)."""
    import copy

    from omni.core.logging import make_run_dir
    from omni.core.seed import seed_everything
    from omni.data.multimodal.image_text import make_scene
    from omni.imagegen.vae import TinyVAE
    from omni.nn.modern.model import ModernConfig, ModernGPT
    from omni.tokenizers.bpe import BPETokenizer
    from omni.tokenizers.vq import SceneImages
    from omni.train.loop import train

    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    if cfg.train.init_from:  # start the backbone from an earlier language model
        from omni.train.sft import load_base
        lm, tok = load_base(cfg, device)
    else:
        captions = "\n".join(make_scene(10**7 + i)["caption"] for i in range(2000))
        tok = BPETokenizer.train(captions, cfg.model.vocab_size)
        cfg.model.vocab_size = tok.vocab_size
        lm = ModernGPT(ModernConfig.from_config(cfg))
    vae = TinyVAE(z=cfg.imagegen.latent_channels)
    vae_cfg = copy.deepcopy(cfg)  # the VAE trains first, for a fifth of the steps
    vae_cfg.train.max_steps, vae_cfg.optim.lr = max(1, cfg.train.max_steps // 5), 2e-3
    train(vae, SceneImages(cfg.imagegen.image_size), vae_cfg, hooks, None, None, device)
    data = CaptionedLatents(tok, vae, seed=cfg.run.seed)
    model = CaptionToImage(lm, FlowHead(cfg.model.d_model, cfg.imagegen.latent_channels), vae,
                           data.scale)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    tok.save(run_dir / "checkpoints" / "last" / "tokenizer.json")
    return model, tok, summary
