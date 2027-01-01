# GENERATED from chapters/ch14_audio/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch14_audio (see its README for the explanation)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.audio.encoder import AudioEncoder
from omni.audio.wer import wer
from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.multimodal.audio_text import (
    ALPHABET,
    AudioTextBatches,
    batch_features,
    ids_to_text,
)
from omni.train.loop import train


class CTCModel(nn.Module):
    """An audio encoder plus a linear layer over characters, trained with the CTC loss."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder, self.head = encoder, nn.Linear(encoder.width, len(ALPHABET) + 1)

    def forward(self, batch, targets=None):
        """batch {"mel", "mel_lengths"} -> (log-probabilities (B, T, classes), CTC loss or None)."""
        log_probs = self.head(self.encoder(batch["mel"])).log_softmax(-1)
        if targets is None:
            return log_probs, None
        frames = self.encoder.out_frames(batch["mel_lengths"])
        loss = F.ctc_loss(log_probs.transpose(0, 1), targets["ids"], frames, targets["lengths"],
                          zero_infinity=True)
        return log_probs, loss


def greedy_decode(log_probs, lengths):
    """Best class per frame, repeats merged, blanks dropped: (B, T, C) -> list of strings."""
    out = []
    for row, n in zip(log_probs.argmax(-1), lengths, strict=True):
        ids = torch.unique_consecutive(row[:n]).tolist()
        out.append(ids_to_text([i for i in ids if i != 0]))
    return out


@torch.no_grad()
def transcribe(model, waves):
    """Greedy CTC transcripts for a list of waveforms."""
    model.eval()
    device = next(model.parameters()).device
    mel, lengths = batch_features(waves)
    log_probs, _ = model({"mel": mel.to(device), "mel_lengths": lengths.to(device)})
    return greedy_decode(log_probs, model.encoder.out_frames(lengths))


def evaluate_wer(model, records, batch_size=16):
    """(word error rate, [(reference, output), ...]) over records with "audio" and "text"."""
    pairs = []
    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        outputs = transcribe(model, [r["audio"] for r in chunk])
        pairs += [(r["text"], out) for r, out in zip(chunk, outputs, strict=True)]
    return wer([r for r, _ in pairs], [h for _, h in pairs]), pairs


def train_asr(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a from-scratch encoder with CTC on data.path; return (model, data, summary)."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    a = cfg.audio
    model = CTCModel(AudioEncoder(a.n_mels, a.width, a.layers, a.heads, downsample=4))
    source = cfg.data.path or "synthetic:tones"
    source = source if source.startswith("synthetic:") else str(cfg.resolve(source))
    data = AudioTextBatches(source, "ctc",
                            seed=cfg.run.seed)
    return model, data, train(model, data, cfg, hooks, run_dir, resume, device)
