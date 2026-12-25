# GENERATED from chapters/ch13_vision/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch13_vision (see its README for the explanation)."""

import torch.nn as nn
import torch.nn.functional as F

REPO = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"  # a fixed version: reproducible results


class SiglipAttention(nn.Module):
    """Bidirectional multi-head attention with separate query, key, value and output layers."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj = nn.Linear(width, width), nn.Linear(width, width)
        self.v_proj, self.out_proj = nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, x):
        """(B, T, C) -> (B, T, C); every token sees every token."""
        B, T, C = x.shape
        q, k, v = (p(x).view(B, T, self.heads, -1).transpose(1, 2)
                   for p in (self.q_proj, self.k_proj, self.v_proj))
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(y.transpose(1, 2).reshape(B, T, C))


class SiglipLayer(nn.Module):
    """Pre-norm transformer layer: attention, then a GELU feed-forward block."""

    def __init__(self, width, heads, hidden):
        super().__init__()
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(width, 1e-6), nn.LayerNorm(width, 1e-6)
        self.self_attn = SiglipAttention(width, heads)
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(width, hidden), "fc2": nn.Linear(hidden, width)})

    def forward(self, x):
        """Attention, then the feed-forward block, each added back to x."""
        x = x + self.self_attn(self.layer_norm1(x))
        h = F.gelu(self.mlp["fc1"](self.layer_norm2(x)), approximate="tanh")
        return x + self.mlp["fc2"](h)


class SiglipVisionTower(nn.Module):
    """SigLIP's image encoder in plain PyTorch, with the published weights' layer names."""

    def __init__(self, image_size=224, patch_size=16, width=768, layers=12, heads=12,
                 hidden=3072):
        super().__init__()
        self.image_size, self.width, self.grid = image_size, width, image_size // patch_size
        self.embeddings = nn.ModuleDict({
            "patch_embedding": nn.Conv2d(3, width, patch_size, stride=patch_size),
            "position_embedding": nn.Embedding(self.grid ** 2, width)})
        self.encoder = nn.ModuleDict({"layers": nn.ModuleList(
            SiglipLayer(width, heads, hidden) for _ in range(layers))})
        self.post_layernorm = nn.LayerNorm(width, eps=1e-6)

    def patch_features(self, images):
        """(B, 3, H, W) in [-1, 1] -> (B, grid * grid, width), resizing to image_size first."""
        if images.shape[-1] != self.image_size:
            images = F.interpolate(images, size=(self.image_size,) * 2, mode="bilinear",
                                   antialias=True)
        x = self.embeddings["patch_embedding"](images).flatten(2).transpose(1, 2)
        x = x + self.embeddings["position_embedding"].weight
        for layer in self.encoder["layers"]:
            x = layer(x)
        return self.post_layernorm(x)


def load_siglip2(revision=REVISION):
    """Download SigLIP2-base (about 1.5 GB, once) and return its vision tower with those weights."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(REPO, "model.safetensors", revision=revision)
    tower = SiglipVisionTower()
    with safe_open(path, "pt") as f:  # read only the vision tower's tensors
        state = {k.removeprefix("vision_model."): f.get_tensor(k) for k in f.keys()
                 if k.startswith("vision_model.") and not k.startswith("vision_model.head.")}
    tower.load_state_dict(state)
    return tower.eval()
