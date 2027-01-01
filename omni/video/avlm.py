# GENERATED from chapters/ch15_video/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch15_video (see its README for the explanation)."""

import shutil

import torch
import torch.nn as nn

from omni.audio.speech_lm import AudioConnector, build_audio_encoder
from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.multimodal.audio_text import batch_features
from omni.data.multimodal.collate import to_images
from omni.data.multimodal.video_text import VideoTextBatches, av_layout, make_clip
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.nn.modern.mrope import layout_positions, mrope_angles
from omni.train.loop import train
from omni.video.interleave import layout_tokens
from omni.vision.vlm import ImageConnector, MultimodalLM, build_encoder, initialize, stage_tokenizer


class VideoConnector(nn.Module):
    """Chapter 13's image connector on every frame: (B, F, 3, H, W) -> (B, F * n, d_model)."""

    def __init__(self, frames):
        super().__init__()
        self.frames = frames

    def n_tokens_for(self, video):
        """Tokens for a batch of sampled frames."""
        return video.shape[1] * self.frames.n_tokens

    def forward(self, video):
        """Encode all frames at once, then put them back in time order per clip."""
        out = self.frames(video.flatten(0, 1))
        return out.reshape(video.shape[0], -1, out.shape[-1])


class AVModel(MultimodalLM):
    """A multimodal model whose rotary angles come from time, row and column ids."""

    def forward(self, batch, targets=None, cache=None, rope=None):
        """batch also holds "positions" (B, 3, T); they set the rotation of every token."""
        c = self.lm.config
        rope = mrope_angles(batch["positions"], c.d_model // c.n_heads, c.rope_base)
        return super().forward(batch, targets, cache=cache, rope=rope)


def build_av_model(cfg, tok):
    """An AVModel with video and audio connectors, sized and initialized from the config."""
    cfg.model.vocab_size = tok.vocab_size
    d = cfg.model.d_model
    image = ImageConnector(build_encoder(cfg.vision), d, cfg.vision.projector,
                           cfg.vision.token_compress)
    audio = AudioConnector(build_audio_encoder(cfg.audio), d, cfg.audio.frame_rate_hz)
    model = AVModel(ModernGPT(ModernConfig.from_config(cfg)),
                    {"video": VideoConnector(image), "audio": audio},
                    {"video": tok.special["<|video|>"], "audio": tok.special["<|audio|>"]})
    frozen = ((["vision.encoder"] if cfg.vision.freeze_encoder else [])
              + (["audio.encoder"] if cfg.audio.freeze_encoder else []))
    return initialize(model, cfg, frozen)


@torch.no_grad()
def av_answer(model, tok, clip, question, cfg, max_new_tokens=6):
    """Greedy answer to a question about one clip."""
    model.eval()
    device = next(model.parameters()).device
    mel = batch_features([clip["audio"]], cfg.audio.window_seconds)[0].to(device)
    grid = int(model.connectors["video"].frames.n_tokens ** 0.5)
    frames, layout = av_layout(clip, cfg.video.fps, cfg.video.max_frames, grid,
                               model.connectors["audio"].n_tokens_for(mel))
    video = to_images(list(frames), cfg.vision.image_size)[None].to(device)
    ids = [tok.special[f"<|{n}|>"] for n in layout_tokens(layout)] + tok.encode(question)
    out, eos, text = [], tok.special["<|eos|>"], len(ids) - len(layout_tokens(layout))
    for _ in range(max_new_tokens):
        positions = layout_positions(layout + [("text", text + len(out))])[None].to(device)
        batch = {"input_ids": torch.tensor([ids + out], device=device), "positions": positions,
                 "video": video, "audio": mel}
        token = int(model(batch)[0][0, -1].argmax())
        if token == eos:
            break
        out.append(token)
    return tok.decode(out).strip()


def av_text(cfg, count=500):
    """Question-answer text, for training a tokenizer."""
    return "\n".join(qa["q"] + " " + qa["a"] for i in range(count)
                     for qa in make_clip(10**7 + i)["qa"])


def train_av(cfg, resume=None, hooks=None, device=DEVICE):
    """Train an audio-visual model on data.path; return (model, tok, data, summary)."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    tok = stage_tokenizer(cfg, run_dir, av_text)
    model = build_av_model(cfg, tok)
    source = cfg.data.path or "synthetic:av-shapes"
    source = source if source.startswith("synthetic:") else str(cfg.resolve(source))
    grid = int(model.connectors["video"].frames.n_tokens ** 0.5)
    data = VideoTextBatches(source, tok, grid, model.connectors["audio"].n_tokens_for, cfg,
                            cfg.run.seed)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    return model, tok, data, summary


def av_accuracy(model, tok, clips, cfg):
    """{question: share answered exactly right} over clips, plus "all"."""
    scores = {}
    for clip in clips:
        for qa in clip["qa"]:
            right = av_answer(model, tok, clip, qa["q"], cfg) == qa["a"]
            scores.setdefault(qa["q"], []).append(right)
    scores["all"] = [x for v in scores.values() for x in v]
    return {q: sum(v) / len(v) for q, v in scores.items()}
