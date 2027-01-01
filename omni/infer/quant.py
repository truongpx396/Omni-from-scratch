# GENERATED from chapters/ch23_inference_serving/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch23_inference_serving (see its README for the explanation)."""

import torch
import torch.nn as nn

from omni.core.device import DEVICE


def quantize_int8(w):
    """(int8 weights, scale per row): w is close to q * scale."""
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127
    return torch.round(w / scale).clamp(-127, 127).to(torch.int8), scale


def quantize_int4(w, group=128):
    """(packed uint8, scale per group): two 4-bit integers per byte, groups along the inputs."""
    out_f, in_f = w.shape
    g = w.reshape(out_f, in_f // group, group)
    scale = g.abs().amax(dim=2, keepdim=True).clamp(min=1e-12) / 7
    q = (torch.round(g / scale).clamp(-8, 7) + 8).to(torch.uint8).reshape(out_f, in_f)
    return q[:, 0::2] | (q[:, 1::2] << 4), scale


def dequantize_int4(packed, scale, group=128):
    """Unpack two 4-bit integers per byte and scale each group back to floats."""
    q = torch.stack([packed & 15, packed >> 4], dim=2).reshape(packed.shape[0], -1)
    g = (q.float() - 8).reshape(q.shape[0], -1, group)
    return (g * scale).reshape(q.shape[0], -1)


class QuantLinear(nn.Module):
    """A linear layer with int8 or int4 weights, turned back into floats on each call."""

    def __init__(self, linear, mode="int8", group=128):
        super().__init__()
        self.mode, self.group = mode, group
        w = linear.weight.detach().float()
        q, scale = quantize_int8(w) if mode == "int8" else quantize_int4(w, group)
        self.register_buffer("q", q)
        self.register_buffer("scale", scale.to(torch.float16))
        self.bias = linear.bias

    def weight_float(self):
        """The approximate float weight."""
        if self.mode == "int8":
            return self.q.float() * self.scale.float()
        return dequantize_int4(self.q, self.scale.float(), self.group)

    def forward(self, x):
        """x @ W.T (+ bias), with W rebuilt from the integers."""
        y = x @ self.weight_float().to(x.dtype).T
        return y if self.bias is None else y + self.bias


def quantize_model(model, mode="int8", group=128, skip=("head",)):
    """Replace linear layers (except those named in skip) with QuantLinear; returns the model."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear) or name in skip:
                continue
            if mode == "int8" or child.in_features % group == 0:  # int4 needs whole groups
                setattr(parent, name, QuantLinear(child, mode, group))
    return model


def load_quantized(ckpt, cfg, device=DEVICE):
    """A Chapter 22 bundle from a folder written by `omni quantize` (quant.json: mode, group)."""
    import json

    from omni.bench.harness import build_model
    from omni.cli.chat import CHAT_STAGES
    from omni.core.checkpoint import load_checkpoint
    from omni.eval.harness import Bundle
    from omni.tokenizers.bpe import BPETokenizer

    settings = json.loads((ckpt / "quant.json").read_text(encoding="utf-8"))
    model = quantize_model(build_model(cfg), settings["mode"], settings["group"])
    load_checkpoint(ckpt, model, restore_rng=False)
    kind = "chat" if cfg.train.stage in CHAT_STAGES else "text"
    return Bundle(kind, model.to(device).eval(), BPETokenizer.load(ckpt / "tokenizer.json"), cfg,
                  ckpt)


def model_bytes(model):
    """Bytes of all parameters and buffers (shared tensors count once)."""
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            total += t.numel() * t.element_size()
    return total
