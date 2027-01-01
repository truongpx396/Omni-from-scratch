# GENERATED from chapters/ch14_audio/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch14_audio (see its README for the explanation)."""

import shutil
from pathlib import Path

import torch.nn as nn
import torch.nn.functional as F

from omni.audio.encoder import AudioEncoder
from omni.audio.wer import wer
from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.multimodal.audio_text import (
    AudioTextBatches,
    batch_features,
    load_audio_records,
    synthetic,
)
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.train.loop import train
from omni.vision.projector import make_projector
from omni.vision.vlm import (
    MultimodalLM,
    answer,
    initialize,
    load_weights,
    resolve_checkpoint,
    stage_tokenizer,
)


class AudioConnector(nn.Module):
    """Audio encoder, then frame stacking down to frame_rate, then a projector: sound -> vectors."""

    def __init__(self, encoder, d_model, frame_rate=12.5, projector="mlp2"):
        super().__init__()
        self.encoder, self.stack = encoder, max(1, round(encoder.frame_rate / frame_rate))
        self.projector = make_projector(projector, encoder.width * self.stack, d_model)

    def n_tokens_for(self, mel):
        """Tokens that a (padded) batch of log-mel features becomes."""
        return -(-self.encoder.out_frames(mel.shape[-1]) // self.stack)

    def forward(self, mel):
        """(B, n_mels, T) -> (B, n_tokens_for(mel), d_model)."""
        x = self.encoder(mel)
        x = F.pad(x, (0, 0, 0, -x.shape[1] % self.stack))  # pad time to a multiple of stack
        return self.projector(x.reshape(x.shape[0], -1, x.shape[2] * self.stack))


def build_audio_encoder(a, pretrained=True):
    """The audio encoder that audio.encoder names; pretrained=False skips loading its weights."""
    if a.encoder == "reused:audio_encoder":
        from omni.audio.reused_whisper import WhisperEncoder, load_whisper_encoder
        return load_whisper_encoder() if pretrained else WhisperEncoder()
    encoder = AudioEncoder(a.n_mels, a.width, a.layers, a.heads, downsample=4)
    if pretrained and a.encoder and a.encoder.startswith("scratch:"):  # our own trained encoder
        spec = a.encoder.removeprefix("scratch:")
        load_weights(encoder, resolve_checkpoint(spec if Path(spec).exists() else
                                                 f"artifact:{spec}"), "encoder.")
    return encoder


def build_speech_lm(cfg, tok, pretrained=True):
    """A MultimodalLM with an audio connector; pretrained=False only builds it, for loading."""
    cfg.model.vocab_size = tok.vocab_size
    lm = ModernGPT(ModernConfig.from_config(cfg))
    connector = AudioConnector(build_audio_encoder(cfg.audio, pretrained), cfg.model.d_model,
                               cfg.audio.frame_rate_hz)
    model = MultimodalLM(lm, {"audio": connector}, {"audio": tok.special["<|audio|>"]})
    frozen = ["audio.encoder"] if cfg.audio.freeze_encoder else []
    return initialize(model, cfg, frozen, pretrained)


def speech_text(cfg, count=2000):
    """Transcripts from the configured data, for training a tokenizer."""
    path = cfg.data.path or "synthetic:tones"
    records = ([synthetic(path, 10**7 + i) for i in range(count)]
               if path.startswith("synthetic:") else load_audio_records(cfg.resolve(path)))
    return "\n".join(r["text"] for r in records)


def train_speech_lm(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a speech-in language model on data.path; return (model, tok, data, summary)."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    tok = stage_tokenizer(cfg, run_dir, speech_text)
    model = build_speech_lm(cfg, tok)
    source = cfg.data.path or "synthetic:tones"
    source = source if source.startswith("synthetic:") else str(cfg.resolve(source))
    data = AudioTextBatches(source, "lm", tok, model.connectors["audio"].n_tokens_for,
                            cfg.run.seed, cfg.audio.window_seconds)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    return model, tok, data, summary


def speech_wer(model, tok, records, window=0.0):
    """Word error rate of the model's transcripts ("<|audio|>transcribe:") for records."""
    device = next(model.parameters()).device
    outputs = [answer(model, tok, {"audio": batch_features([r["audio"]], window)[0].to(device)},
                      "<|audio|>transcribe:", max_new_tokens=40) for r in records]
    return wer([r["text"] for r in records], outputs), outputs
