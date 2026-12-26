"""Server checks for Chapter 23 (contracts/serving-api.md), with FastAPI's in-process client."""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from omni.cli import serve  # noqa: E402
from omni.infer.server import VOICES, create_app, pcm16  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ch23_tiny import speaking_model, text_model, tokenizer  # noqa: E402

TOK = tokenizer()


def client(speaks=False, pace=0.0, max_frames=12):
    """A test client for a tiny chat or speaking model."""
    model = speaking_model(TOK) if speaks else text_model(TOK.vocab_size)
    app = create_app(model, TOK, "speech-out" if speaks else "chat", run_id="tiny", pace=pace,
                     max_frames=max_frames)
    return TestClient(app)


def receive_turn(ws):
    """Messages until turn.done: (JSON messages, number of binary audio messages)."""
    messages, audio = [], 0
    while True:
        message = ws.receive()
        if message.get("bytes") is not None:
            audio += 1
            continue
        messages.append(__import__("json").loads(message["text"]))
        if messages[-1]["type"] == "turn.done":
            return messages, audio


def test_health_and_demo_page():
    c = client()
    assert c.get("/health").json() == {"status": "ok", "model": "tiny", "quant": "none",
                                       "device": "cpu", "kind": "chat", "speaks": False}
    page = c.get("/")
    assert page.status_code == 200 and "/v1/realtime" in page.text


def test_chat_endpoint_shapes():
    reply = client(speaks=True).post("/v1/chat", json={
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        "speak": True, "max_tokens": 4}).json()
    assert set(reply) == {"text", "audio", "sample_rate", "usage", "latency_ms"}
    assert isinstance(reply["audio"], str) and reply["latency_ms"]["first_audio"] is not None
    silent = client().post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}],
                                            "max_tokens": 3}).json()
    assert silent["audio"] is None and "first_token" in silent["latency_ms"]
    refused = client().post("/v1/chat", json={"messages": [{"role": "user", "content": [
        {"type": "image", "data": "AAAA"}]}]})
    assert refused.status_code == 400


def test_realtime_messages_in_both_directions():
    with client(speaks=True).websocket_connect("/v1/realtime") as ws:
        ws.send_json({"type": "session.start", "speak": True, "voice": "tone"})
        tone = 0.5 * np.sin(np.arange(16000) / 16000 * 2 * np.pi * 440)
        for i in range(0, 16000, 1280):  # 1 s of speech, then 1 s of silence, in 80 ms chunks
            ws.send_bytes(pcm16(tone[i:i + 1280]))
        for _ in range(13):
            ws.send_bytes(pcm16(np.zeros(1280)))
        states = [ws.receive_json() for _ in range(3)]
        assert [m.get("state", m.get("code")) for m in states] == ["speech_start", "speech_end",
                                                                   "no_asr"]
        ws.send_json({"type": "input.text", "text": "hello"})
        ws.send_json({"type": "input.end"})
        messages, audio = receive_turn(ws)
    kinds = {m["type"] for m in messages}
    assert {"text.delta", "turn.done"} <= kinds and audio > 0
    latency = messages[-1]["latency_ms"]
    assert latency["first_token"] is not None and latency["first_audio"] is not None


def test_interrupt_stops_audio_within_200_ms():
    with client(speaks=True, pace=1.0, max_frames=200).websocket_connect("/v1/realtime") as ws:
        ws.send_json({"type": "session.start", "speak": True})
        ws.send_json({"type": "input.text", "text": "hello"})
        ws.send_json({"type": "input.end"})
        while ws.receive().get("bytes") is None:  # wait for the first audio chunk
            pass
        ws.send_json({"type": "interrupt"})
        sent = time.perf_counter()
        messages, audio = receive_turn(ws)
    done = messages[-1]
    assert done["interrupted"] and done["stopped_after_ms"] < 200
    assert time.perf_counter() - sent < 1.0 and done["audio_chunks"] < 10


def test_interrupt_after_generation_finished_still_cuts_playback():
    """A short answer is fully made at once but plays for about a second: cutting it still counts."""
    with client(speaks=True, pace=1.0, max_frames=12).websocket_connect("/v1/realtime") as ws:
        ws.send_json({"type": "session.start", "speak": True})
        ws.send_json({"type": "input.text", "text": "hello"})
        ws.send_json({"type": "input.end"})
        while ws.receive().get("bytes") is None:
            pass
        time.sleep(0.2)  # long enough for the worker to finish every frame
        ws.send_json({"type": "interrupt"})
        messages, audio = receive_turn(ws)
    done = messages[-1]
    assert done["interrupted"] and done["stopped_after_ms"] < 200


def test_local_only_by_default_and_no_voice_uploads():
    import argparse

    parser = argparse.ArgumentParser()
    serve.add_arguments(parser)
    assert parser.parse_args(["--ckpt", "x"]).host == "127.0.0.1"
    app = create_app(text_model(TOK.vocab_size), TOK, "chat")
    assert not any("voice" in getattr(route, "path", "") for route in app.routes)
    assert VOICES == ("tone",)
    with TestClient(app).websocket_connect("/v1/realtime") as ws:
        ws.send_json({"type": "session.start", "voice": "my-own-voice.wav"})
        assert ws.receive_json()["code"] == "voice"
