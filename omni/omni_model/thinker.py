# GENERATED from chapters/ch20_omni/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch20_omni (see its README for the explanation)."""

import copy

import torch
import torch.nn as nn

from omni.nn.modern.mrope import mrope_angles
from omni.vision.vlm import MultimodalLM

MODALITIES = ("text", "image", "audio", "video")


class OmniThinker(MultimodalLM):
    """A MultimodalLM for every modality; time-aligned rotary angles when a batch has them."""

    def modality_ids(self, input_ids):
        """(B, T): 0 for text tokens, else the index in MODALITIES of the placeholder's kind."""
        ids = torch.zeros_like(input_ids)
        for name, token in self.token_ids.items():
            ids[input_ids == token] = MODALITIES.index(name)
        return ids

    def forward(self, batch, targets=None, cache=None, rope=None):
        """Like MultimodalLM; audio-video batches carry "positions" (B, 3, T)."""
        for module in self.lm.modules():
            if isinstance(module, ModalityFFN):  # section 4's option: tell it each token's kind
                module.modality = self.modality_ids(batch["input_ids"])
        if "positions" in batch:
            c = self.lm.config
            rope = mrope_angles(batch["positions"], c.d_model // c.n_heads, c.rope_base)
        return super().forward(batch, targets, cache=cache, rope=rope)


class ModalityFFN(nn.Module):
    """Mixture of transformers: one copy of a feed-forward layer per modality (section 4)."""

    def __init__(self, ffn, n=4):  # one copy for each of MODALITIES
        super().__init__()
        self.ffns, self.modality = nn.ModuleList(copy.deepcopy(ffn) for _ in range(n)), None

    def forward(self, x):
        """Each token goes through its own modality's copy."""
        if self.modality is None or self.modality.shape != x.shape[:2]:
            return self.ffns[0](x)  # no modality ids (or a cached step): the text copy
        out = torch.zeros_like(x)
        for m, ffn in enumerate(self.ffns):
            mask = self.modality == m
            if mask.any():
                out[mask] = ffn(x[mask])
        return out


def mixture_of_transformers(thinker):
    """Give every block one feed-forward copy per modality; they start equal."""
    for block in thinker.lm.blocks:
        block.ffn = ModalityFFN(block.ffn)
    return thinker
