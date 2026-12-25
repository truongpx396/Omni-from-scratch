"""Overfit test: a from-scratch speech recognizer memorizes 4 real LibriSpeech clips."""

from pathlib import Path

import torch

from omni.audio.asr import CTCModel, transcribe
from omni.audio.encoder import AudioEncoder
from omni.data.multimodal.audio_text import batch_features, load_audio_records, text_to_ids

SAMPLES = Path(__file__).resolve().parents[3] / "data" / "samples" / "audio" / "transcripts.jsonl"


def test_ctc_model_memorizes_four_clips():
    torch.manual_seed(0)
    clips = load_audio_records(SAMPLES)[:4]
    model = CTCModel(AudioEncoder(width=96, layers=2, heads=4, downsample=4))
    mel, lengths = batch_features([c["audio"] for c in clips])
    ids = [torch.tensor(text_to_ids(c["text"])) for c in clips]
    targets = {"ids": torch.nn.utils.rnn.pad_sequence(ids, batch_first=True),
               "lengths": torch.tensor([len(i) for i in ids])}
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for _ in range(400):
        loss = model({"mel": mel, "mel_lengths": lengths}, targets)[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < 0.1
    assert transcribe(model, [c["audio"] for c in clips]) == [c["text"] for c in clips]
