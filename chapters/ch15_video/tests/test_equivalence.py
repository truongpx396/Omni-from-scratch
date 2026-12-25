"""With ordinary text positions, the audio-visual model equals Chapter 13's multimodal model."""

import torch

from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.nn.modern.mrope import layout_positions
from omni.video.avlm import AVModel
from omni.vision.vlm import MultimodalLM


def test_text_positions_give_the_same_logits_as_ordinary_rope():
    torch.manual_seed(0)
    lm = ModernGPT(ModernConfig(vocab_size=40, seq_len=32, d_model=32, n_layers=2, n_heads=4))
    av, plain = AVModel(lm, {}, {}).eval(), MultimodalLM(lm, {}, {}).eval()
    ids = torch.randint(0, 40, (2, 12))
    positions = torch.stack([layout_positions([("text", 12)])] * 2)
    with torch.no_grad():
        assert torch.allclose(av({"input_ids": ids, "positions": positions})[0],
                              plain({"input_ids": ids})[0], atol=1e-5)
