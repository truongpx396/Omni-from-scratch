# GENERATED from chapters/ch14_audio/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch14_audio (see its README for the explanation)."""

import torch.nn as nn
import torch.nn.functional as F

REPO = "openai/whisper-base"
REVISION = "e37978b90ca9030d5170a5c07aadb050351a65bb"  # a fixed version: reproducible results


class WhisperLayer(nn.Module):
    """Pre-norm transformer layer with Whisper's names (the key projection has no bias)."""

    def __init__(self, width, heads, hidden):
        super().__init__()
        self.heads = heads
        self.self_attn = nn.ModuleDict({"q_proj": nn.Linear(width, width),
                                        "k_proj": nn.Linear(width, width, bias=False),
                                        "v_proj": nn.Linear(width, width),
                                        "out_proj": nn.Linear(width, width)})
        self.self_attn_layer_norm, self.final_layer_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.fc1, self.fc2 = nn.Linear(width, hidden), nn.Linear(hidden, width)

    def forward(self, x):
        """Attention, then the feed-forward block, each added back to x."""
        B, T, C = x.shape
        h, a = self.self_attn_layer_norm(x), self.self_attn
        q, k, v = (a[n](h).view(B, T, self.heads, -1).transpose(1, 2)
                   for n in ("q_proj", "k_proj", "v_proj"))
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, C)
        x = x + a["out_proj"](y)
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class WhisperEncoder(nn.Module):
    """Whisper's audio encoder in plain PyTorch: log-mel (B, 80, T) -> (B, T / 2, width)."""

    def __init__(self, n_mels=80, width=512, layers=6, heads=8, hidden=2048, positions=1500):
        super().__init__()
        self.width, self.frame_rate = width, 50.0
        self.conv1 = nn.Conv1d(n_mels, width, 3, padding=1)
        self.conv2 = nn.Conv1d(width, width, 3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(positions, width)
        self.layers = nn.ModuleList(WhisperLayer(width, heads, hidden) for _ in range(layers))
        self.layer_norm = nn.LayerNorm(width)

    def out_frames(self, n):
        """Frames out for n frames in: the second convolution halves them."""
        return (n + 1) // 2

    def forward(self, mel):
        """(B, n_mels, T <= 3000) -> (B, out_frames(T), width)."""
        x = F.gelu(self.conv2(F.gelu(self.conv1(mel)))).transpose(1, 2)
        x = x + self.embed_positions.weight[: x.shape[1]]
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


def load_whisper_encoder(revision=REVISION):
    """Download Whisper-base (about 290 MB, once) and return its encoder with those weights."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(REPO, "model.safetensors", revision=revision)
    encoder = WhisperEncoder()
    with safe_open(path, "pt") as f:
        prefix = "model.encoder."
        state = {k.removeprefix(prefix): f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    encoder.load_state_dict(state)
    return encoder.eval()
