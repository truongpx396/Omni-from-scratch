"""Reference checks for Chapter 17: the delay pattern, Talker shapes, targets and latency."""

import torch

from omni.audio.delay_pattern import build_delay, unbuild_delay
from omni.audio.latency import LatencyMeter
from omni.audio.talker import Talker, ThinkerTalker
from omni.data.multimodal.synth_speech import speak
from omni.nn.modern.model import ModernConfig, ModernGPT


def test_delay_pattern_round_trip_for_8_codebooks():
    codes = torch.randint(0, 1024, (3, 8, 20))
    delayed = build_delay(codes, pad=-1)
    assert delayed.shape == (3, 8, 27)
    assert torch.equal(unbuild_delay(delayed), codes)
    assert (delayed[:, 5, :5] == -1).all() and torch.equal(delayed[:, 5, 5:25], codes[:, 5])


def tiny_pair(cond_len=6):
    """A ThinkerTalker with a 32-wide Thinker and a 3-codebook Talker."""
    torch.manual_seed(0)
    thinker = ModernGPT(ModernConfig(vocab_size=50, seq_len=32, d_model=32, n_layers=1, n_heads=4))
    talker = Talker(32, n_codebooks=3, codebook_size=16, d_model=24, n_layers=1, n_heads=2)
    return ThinkerTalker(thinker, talker, pad_id=0, cond_len=cond_len)


def test_talker_conditioning_shapes_from_thinker_hidden_states():
    model = tiny_pair()
    cond = model.hidden([[5, 6], [7, 8, 9, 10]])
    assert cond.shape == (2, 6, 32) and not cond.requires_grad
    steps = torch.full((2, 3, 9), model.talker.start)
    logits, _ = model({"cond": cond, "steps": steps})
    assert logits.shape == (2, 3, 9, 16 + 3)
    assert all(not p.requires_grad for p in model.thinker.parameters())


def test_targets_end_on_codebook_zero_then_delay():
    talker = tiny_pair().talker
    codes = torch.tensor([[1, 2], [3, 4], [5, 6]])
    targets = talker.targets(codes)
    assert targets.shape == (3, 5)
    assert targets[0].tolist() == [1, 2, talker.end, talker.pad, talker.pad]
    assert targets[2].tolist() == [talker.pad, talker.pad, 5, 6, talker.pad]


def test_latency_meter_with_an_injected_clock():
    ticks = iter([0.0, 0.25, 1.0])  # start, first chunk, end (seconds)
    report = LatencyMeter(clock=lambda: next(ticks)).measure(iter(["a", "b", "c"]))
    assert report["first_audio_ms"] == 250.0 and report["total_ms"] == 1000.0
    assert report["chunks"] == ["a", "b", "c"]


def test_builtin_voice_is_deterministic_and_hop_aligned():
    a, b = speak("stop go"), speak("stop go")
    assert (a == b).all() and len(a) % 1280 == 0 and len(speak("stop go left")) > len(a)
