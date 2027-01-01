# GENERATED from chapters/ch13_vision/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch13_vision (see its README for the explanation)."""

import shutil
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file

from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.multimodal.collate import ImageTextBatches, build_example, to_images
from omni.data.multimodal.image_text import load_records, make_scene
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.tokenizers.bpe import BPETokenizer
from omni.train.loop import train
from omni.vision.compress import pixel_shuffle
from omni.vision.projector import make_projector
from omni.vision.vit import ViT


class ImageConnector(nn.Module):
    """Encoder, then token compression, then projector: one image becomes n_tokens vectors."""

    def __init__(self, encoder, d_model, projector="mlp2", compress="none"):
        super().__init__()
        self.encoder, self.merge = encoder, 2 if compress == "pixel_shuffle_2x2" else 1
        self.n_tokens = encoder.grid ** 2 // self.merge ** 2
        self.projector = make_projector(projector, encoder.width * self.merge ** 2, d_model)

    def n_tokens_for(self, images):
        """Tokens these images become: the same for every image."""
        return self.n_tokens

    def forward(self, images):
        """(B, 3, H, W) images -> (B, n_tokens, d_model)."""
        features = self.encoder.patch_features(images)
        if self.merge > 1:
            features = pixel_shuffle(features, self.merge)
        return self.projector(features)


class MultimodalLM(nn.Module):
    """A language model that reads media: connector outputs replace placeholder tokens."""

    def __init__(self, lm, connectors, token_ids):
        super().__init__()
        self.lm, self.connectors = lm, nn.ModuleDict(connectors)
        self.token_ids = dict(token_ids)  # connector name -> placeholder token id

    def embed(self, input_ids, media):
        """Token vectors, with each connector's vectors written into its placeholder slots."""
        x = self.lm.tok_emb(input_ids)
        for name, inputs in media.items():
            if inputs is None:
                continue
            vectors = self.connectors[name](inputs)
            slots = input_ids == self.token_ids[name]
            assert slots.sum() == vectors.shape[0] * vectors.shape[1], f"{name}: slots != tokens"
            x = x.masked_scatter(slots[..., None].expand_as(x), vectors.to(x.dtype))
        return x

    def forward(self, batch, targets=None, cache=None, rope=None):
        """batch: {"input_ids": (B, T), plus media by connector name} -> (logits, loss)."""
        ids = batch["input_ids"]
        media = {name: batch.get(name) for name in self.connectors}
        return self.lm(ids, targets, cache=cache, embeds=self.embed(ids, media), rope=rope)


@torch.no_grad()
def answer(model, tok, media, prompt, max_new_tokens=16):
    """Greedy answer to prompt (with placeholders) about media, e.g. {"image": (1, 3, H, W)}."""
    model.eval()
    counts = {f"<|{name}|>": c.n_tokens_for(media[name])
              for name, c in model.connectors.items() if name in media}
    device = next(model.parameters()).device
    media = {name: x.to(device) for name, x in media.items()}  # the inputs go where the model is
    ids = torch.tensor([build_example(tok, prompt, "", counts)[0]], device=device)  # the prompt
    cache = model.lm.new_cache()
    logits, _ = model({"input_ids": ids, **media}, cache=cache)
    out, eos = [], tok.special["<|eos|>"]
    for _ in range(max_new_tokens):
        token = int(logits[0, -1].argmax())
        if token == eos:
            break
        out.append(token)
        logits, _ = model.lm(torch.tensor([[token]], device=device), cache=cache)
    return tok.decode(out).strip()


def resolve_checkpoint(spec):
    """A checkpoint folder from 'artifact:<id>' (downloaded and verified) or a local path."""
    if spec.startswith("artifact:"):
        from omni.core.artifacts import fetch
        return fetch(spec.removeprefix("artifact:"))
    return Path(spec)


def load_weights(module, folder, prefix="", partial=False):
    """Load the tensors under prefix from folder/model.safetensors; partial allows missing parts."""
    state = load_file(str(Path(folder) / "model.safetensors"))
    sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    missing, unexpected = module.load_state_dict(sub, strict=False)
    params = dict(module.named_parameters(remove_duplicate=False))
    loaded = {id(params[k]) for k in sub if k in params}
    lost = [k for k in missing if id(params.get(k)) not in loaded]  # tied weights load once
    if unexpected or (lost and not partial):
        raise ValueError(f"{folder}: unexpected {unexpected[:3]}, missing {lost[:3]}")


def build_encoder(v, pretrained=True):
    """The image encoder that vision.encoder names; pretrained=False skips loading its weights."""
    if v.encoder == "reused:vision_encoder":
        from omni.vision.reused_siglip import SiglipVisionTower, load_siglip2
        return load_siglip2() if pretrained else SiglipVisionTower()
    vit = ViT(v.image_size, v.patch_size, v.width, v.layers, v.heads)
    if pretrained and v.encoder and v.encoder.startswith("scratch:"):  # e.g. scratch:ch13/vit-tiny
        spec = v.encoder.removeprefix("scratch:")
        folder = resolve_checkpoint(spec if "/" not in spec or Path(spec).exists()
                                    else f"artifact:{spec}")
        load_weights(vit, folder, "connectors.image.encoder.")
    return vit


def freeze(model, names):
    """Stop training the named parts: 'vision.encoder', 'audio.encoder' or 'lm'."""
    parts = {"vision.encoder": [("image", "encoder"), ("video", "frames.encoder")],
             "audio.encoder": [("audio", "encoder")]}
    targets = [model.lm] if "lm" in names else []
    for name in names:
        targets += [model.connectors[c].get_submodule(path) for c, path in parts.get(name, [])
                    if c in model.connectors]
    for target in targets:
        for p in target.parameters():
            p.requires_grad_(False)


def initialize(model, cfg, frozen=(), pretrained=True):
    """Load train.init_from (a language model, or a whole earlier stage), then freeze parts."""
    if pretrained and cfg.train.init_from:
        folder = resolve_checkpoint(cfg.train.init_from)
        keys = load_file(str(folder / "model.safetensors")).keys()
        whole = any(k.startswith("lm.") for k in keys)  # an earlier stage: new parts start fresh
        load_weights(model if whole else model.lm, folder, partial=whole)
    freeze(model, list(cfg.train.freeze) + list(frozen))
    return model


def build_vlm(cfg, tok, pretrained=True):
    """A MultimodalLM with an image connector; pretrained=False only builds it, for loading."""
    cfg.model.vocab_size = tok.vocab_size
    lm = ModernGPT(ModernConfig.from_config(cfg))
    connector = ImageConnector(build_encoder(cfg.vision, pretrained), cfg.model.d_model,
                               cfg.vision.projector, cfg.vision.token_compress)
    model = MultimodalLM(lm, {"image": connector}, {"image": tok.special["<|image|>"]})
    frozen = ["vision.encoder"] if cfg.vision.freeze_encoder else []
    return initialize(model, cfg, frozen, pretrained)


def media_text(cfg, count=2000):
    """Captions and question-answer text from the configured data, for training a tokenizer."""
    path = cfg.data.path or "synthetic:shapes"
    records = ([make_scene(10**7 + i) for i in range(count)] if path == "synthetic:shapes"
               else load_records(cfg.resolve(path)))
    return "\n".join(r["caption"] + "\n" + "\n".join(q["q"] + " " + q["a"] for q in r["qa"])
                     for r in records)


def stage_tokenizer(cfg, run_dir, corpus=media_text):
    """The tokenizer for a media stage; saved as run_dir/tokenizer.json."""
    saved = Path(run_dir) / "tokenizer.json"
    if cfg.data.tokenizer:
        tok = BPETokenizer.load(cfg.resolve(cfg.data.tokenizer))
    elif cfg.train.init_from:
        tok = BPETokenizer.load(resolve_checkpoint(cfg.train.init_from) / "tokenizer.json")
    elif saved.exists():
        tok = BPETokenizer.load(saved)  # a restarted run keeps its tokenizer
    else:
        tok = BPETokenizer.train(corpus(cfg), vocab_size=cfg.model.vocab_size)
    tok.save(saved)
    return tok


def train_vlm(cfg, task, resume=None, hooks=None, device=DEVICE):
    """Train a vision-language model on 'caption', 'qa' or 'both'; return (model, tok, summary)."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    tok = stage_tokenizer(cfg, run_dir)
    model = build_vlm(cfg, tok)
    source = cfg.data.path or "synthetic:shapes"
    source = source if source == "synthetic:shapes" else cfg.resolve(source)
    data = ImageTextBatches(source, tok, model.connectors["image"].n_tokens, cfg.vision.image_size,
                            task, cfg.run.seed)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    return model, tok, summary


def vqa_accuracy(model, tok, records, image_size):
    """Share of questions answered exactly right (visual question answering accuracy)."""
    device = next(model.parameters()).device
    right = total = 0
    for record in records:
        image = to_images([record["image"]], image_size).to(device)
        for qa in record["qa"]:
            right += answer(model, tok, {"image": image}, f"<|image|>{qa['q']}") == qa["a"]
            total += 1
    return right / total
