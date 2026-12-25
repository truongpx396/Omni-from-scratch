"""Reference checks for Chapter 23: audio encoding, the batcher's order, and the early-exit draft."""

import base64
import io
import sys
import wave
from pathlib import Path

import numpy as np
import torch

from omni.infer.batching import Batcher
from omni.infer.speculative import EarlyExit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ch23_tiny import text_model  # noqa: E402


def test_pcm16_and_wav_round_trip():
    pytest_server = __import__("omni.infer.server", fromlist=["pcm16"])
    samples = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 2.0], dtype=np.float32)
    back = pytest_server.from_pcm16(pytest_server.pcm16(samples))
    assert np.allclose(back, np.clip(samples, -1, 1), atol=1e-4)
    data = base64.b64decode(pytest_server.wav_base64(samples, 16000))
    with wave.open(io.BytesIO(data)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes()) == (
            16000, 1, 2, 6)


def test_batcher_returns_answers_in_request_order():
    model = text_model(60)
    batcher = Batcher(model, batch_size=2, max_new_tokens=4)
    prompts = [[1, 2, 3, 4, 5], [6], [7, 8], [9, 10, 11]]
    for p in prompts:
        batcher.submit(p)
    answers, speed = batcher.run()
    single = Batcher(model, batch_size=1, max_new_tokens=4)
    for p in prompts:
        single.submit(p)
    assert answers == single.run()[0] and speed > 0 and batcher.waiting == []


def test_early_exit_draft_uses_the_first_blocks_only():
    model = text_model(60, layers=3)
    ids = torch.randint(0, 60, (2, 7))
    logits, _ = EarlyExit(model, 1)(ids)
    assert logits.shape == (2, 7, 60)
    assert not torch.allclose(logits, model(ids)[0])
    assert torch.allclose(EarlyExit(model, 3)(ids)[0], model(ids)[0], atol=1e-5)
