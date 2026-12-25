# GENERATED from chapters/ch16_tokenizers_vq_codec/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch16_tokenizers_vq_codec (see its README for the explanation)."""

import torch

REPO = "kyutai/mimi"
REVISION = "89091b3e466eb6a9d11e537bf26b144f194978f7"  # a fixed version: reproducible results


class MimiCodec:
    """Kyutai's Mimi codec (24 kHz audio, 12.5 frames per second) behind encode and decode."""

    sample_rate, frame_rate = 24000, 12.5

    def __init__(self, model, n_codebooks=8):
        self.model, self.n_codebooks = model, n_codebooks

    @torch.no_grad()
    def encode(self, wav):
        """(B, samples) at 24 kHz -> codes (B, n_codebooks, frames)."""
        return self.model.encode(wav[:, None], num_quantizers=self.n_codebooks).audio_codes

    @torch.no_grad()
    def decode(self, codes):
        """(B, k, frames) codes -> (B, samples) waveform at 24 kHz."""
        return self.model.decode(codes).audio_values[:, 0]


def load_mimi(n_codebooks=8, revision=REVISION):
    """Download Mimi (about 380 MB, once) through transformers and wrap it."""
    try:
        from transformers import MimiModel
    except ImportError:
        message = "the reused Mimi codec needs transformers: uv sync --group reused"
        raise ImportError(message) from None
    return MimiCodec(MimiModel.from_pretrained(REPO, revision=revision).eval(), n_codebooks)
