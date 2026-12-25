"""Equivalence checks for Chapter 23: batching, speculation, quantization and stream order."""

import sys
from pathlib import Path

import torch

from omni.infer.engine import generate_batch
from omni.infer.quant import (
    QuantLinear,
    dequantize_int4,
    model_bytes,
    quantize_int4,
    quantize_int8,
    quantize_model,
)
from omni.infer.speculative import EarlyExit, speculative_generate
from omni.infer.streaming import stream_turn, text_tokens

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ch23_tiny import speaking_model, text_model, tokenizer  # noqa: E402


@torch.no_grad()
def greedy(model, prompt, n):
    """One prompt alone, with its own cache."""
    cache = model.new_cache()
    logits, out = model(torch.tensor([prompt]), cache=cache)[0], []
    for _ in range(n):
        out.append(int(logits[0, -1].argmax()))
        logits = model(torch.tensor([[out[-1]]]), cache=cache)[0]
    return out


def test_batched_decode_equals_sequential_decode():
    model = text_model(60)
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8, 9, 10], [11]]
    assert generate_batch(model, prompts, 10) == [greedy(model, p, 10) for p in prompts]


def test_batched_decode_stops_each_row_at_its_stop_token():
    model = text_model(60)
    full = greedy(model, [1, 2], 10)
    stop = full[2]
    out = generate_batch(model, [[1, 2], [3]], 10, stop_id=stop)
    assert out[0] == full[:full.index(stop) + 1]
    alone = greedy(model, [3], 10)
    assert out[1] == (alone[:alone.index(stop) + 1] if stop in alone else alone)


def test_speculative_decoding_gives_the_target_greedy_output():
    target = text_model(60, layers=3)
    for k in (1, 3, 5):
        tokens, stats = speculative_generate(target, EarlyExit(target, 1), [5, 6, 7], 15, k=k)
        assert tokens == greedy(target, [5, 6, 7], 15)
        assert stats["target_calls"] <= 15


def test_int8_weight_only_error_and_logits():
    torch.manual_seed(0)
    w = torch.randn(64, 256)
    q, scale = quantize_int8(w)
    assert q.dtype == torch.int8
    assert ((q.float() * scale - w).norm() / w.norm()).item() <= 1e-2
    model = text_model(60)
    ids = torch.randint(0, 60, (1, 12))
    before = model(ids)[0]
    small = quantize_model(model, "int8")
    after = small(ids)[0]
    assert ((after - before).norm() / before.norm()).item() < 0.02
    assert any(isinstance(m, QuantLinear) for m in small.modules())


def test_int4_groupwise_error_bounds_and_packing():
    torch.manual_seed(0)
    w = torch.randn(16, 256)
    packed, scale = quantize_int4(w, group=128)
    assert packed.dtype == torch.uint8 and packed.shape == (16, 128)  # two values per byte
    back = dequantize_int4(packed, scale, group=128)
    step = scale.repeat_interleave(128, dim=1).reshape(16, 256)
    assert ((back - w).abs() <= step / 2 + 1e-6).all()  # at most half a step from the original
    assert ((back - w).norm() / w.norm()).item() < 0.15
    model = text_model(60)
    full = model_bytes(model)
    assert model_bytes(quantize_model(model, "int4", group=32)) < full


def test_streaming_keeps_text_before_audio_and_ends_with_turn_done():
    tok = tokenizer()
    model = speaking_model(tok)
    events = list(stream_turn(model, tok, "hello", speak=True, max_new_tokens=5, max_frames=12))
    kinds = [k for k, _ in events]
    assert kinds[-1] == "turn.done" and "audio.delta" in kinds and "text.delta" in kinds
    first_audio = kinds.index("audio.delta")
    assert "text.delta" not in kinds[first_audio:]
    text = "".join(d for k, d in events if k == "text.delta")
    assert text == "".join(text_tokens(model.thinker, tok, "hello", 5))
    latency = events[-1][1]["latency_ms"]
    assert latency["first_token"] <= latency["first_audio"]


def test_streaming_stops_when_asked():
    tok = tokenizer()
    model = speaking_model(tok)
    calls = iter(range(100))
    events = list(stream_turn(model, tok, "hi", speak=True, max_new_tokens=5, max_frames=40,
                              stop=lambda: next(calls) >= 3))
    assert events[-1][1]["interrupted"] and len(events) <= 5
