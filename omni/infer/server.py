# GENERATED from chapters/ch23_inference_serving/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch23_inference_serving (see its README for the explanation)."""

import asyncio
import base64
import io
import json
import threading
import time
import wave

import numpy as np
import torch

from omni.audio.vad import EnergyVAD, frame_db
from omni.core.device import DEVICE
from omni.core.paths import REPO_ROOT
from omni.infer.streaming import stream_turn

STATIC = REPO_ROOT / "omni" / "infer" / "static"
VOICES = ("tone",)  # built-in synthetic voices only: there is no way to upload one


def pcm16(samples):
    """Float samples in [-1, 1] -> little-endian 16-bit PCM bytes."""
    return (np.clip(np.asarray(samples), -1, 1) * 32767).astype("<i2").tobytes()


def from_pcm16(data):
    """16-bit PCM bytes -> float samples."""
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32767


def wav_base64(samples, rate):
    """Float samples -> a base64 WAV file."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm16(samples))
    return base64.b64encode(buffer.getvalue()).decode()


class Turn:
    """One answer, made in a worker thread; events arrive on an asyncio queue."""

    def __init__(self, loop, model, tok, prompt, speak, chat, max_new_tokens=32, max_frames=200):
        self.queue, self.stop = asyncio.Queue(), threading.Event()
        self.interrupted_at = None

        def work():
            """Run stream_turn and pass each event to the event loop."""
            for event in stream_turn(model, tok, prompt, speak, max_new_tokens, chat,
                                     stop=self.stop.is_set, max_frames=max_frames):
                loop.call_soon_threadsafe(self.queue.put_nowait, event)
            loop.call_soon_threadsafe(self.queue.put_nowait, None)

        threading.Thread(target=work, daemon=True).start()

    def interrupt(self, clock=time.perf_counter):
        """Ask the answer to stop; remember when."""
        if not self.stop.is_set():
            self.interrupted_at = clock()
            self.stop.set()


def create_app(model, tok, kind, run_id="model", quant="none", device=DEVICE, pace=1.0,
               clock=time.perf_counter, max_frames=200):
    """The FastAPI app: GET / and /health, POST /v1/chat, WebSocket /v1/realtime."""
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse

    app = FastAPI(title="omni serve")
    speaks, chat, rate = kind == "speech-out", kind in ("chat", "speech-out"), 16000

    @app.get("/")
    def page():
        """The demo page."""
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        """Model, quantization and device."""
        return {"status": "ok", "model": run_id, "quant": quant, "device": device, "kind": kind,
                "speaks": speaks}

    app.post("/v1/chat")(chat_endpoint(model, tok, kind, speaks, chat, rate, clock, max_frames))
    app.add_api_websocket_route("/v1/realtime", realtime_handler(
        model, tok, speaks, chat, rate, pace, clock, max_frames, WebSocket, WebSocketDisconnect))
    return app


def chat_endpoint(model, tok, kind, speaks, chat, rate, clock, max_frames):
    """The handler of POST /v1/chat."""
    from fastapi import HTTPException

    def chat_once(request: dict):
        """One non-streaming answer to the last user message."""
        parts = request["messages"][-1]["content"]
        parts = [{"type": "text", "text": parts}] if isinstance(parts, str) else parts
        if any(p["type"] != "text" for p in parts):
            raise HTTPException(400, f"this {kind} model takes text only; see Chapter 23")
        text = " ".join(p["text"] for p in parts)
        start = clock()
        events = list(stream_turn(model, tok, text, speaks and request.get("speak", False),
                                  request.get("max_tokens", 32), chat, max_frames=max_frames))
        answer = "".join(d for k, d in events if k == "text.delta")
        audio = [d for k, d in events if k == "audio.delta"]
        return {"text": answer, "audio": wav_base64(np.concatenate(audio), rate) if audio else None,
                "sample_rate": rate, "usage": {"completion_tokens": len(tok.encode(answer))},
                "latency_ms": {**events[-1][1]["latency_ms"], "total": 1000 * (clock() - start)}}

    return chat_once


def send_turn(ws, turn, rate, pace, clock):
    """A coroutine that sends one answer's events, paced, and drops them after an interrupt."""

    async def send():
        """Send text and audio until the answer ends, then turn.done."""
        chunks = 0
        while (event := await turn.queue.get()) is not None:
            kind, data = event
            if kind == "turn.done":
                stopped = turn.interrupted_at and 1000 * (clock() - turn.interrupted_at)
                cut = data["interrupted"] or turn.stop.is_set()  # cut while it was still playing
                await ws.send_json({"type": "turn.done", **data, "interrupted": cut,
                                    "stopped_after_ms": stopped, "audio_chunks": chunks})
            elif turn.stop.is_set():
                continue  # interrupted: nothing more reaches the speaker
            elif kind == "text.delta":
                await ws.send_json({"type": "text.delta", "text": data})
            else:
                await ws.send_bytes(pcm16(data))
                chunks += 1
                await asyncio.sleep(len(data) / rate * pace)  # playback speed

    return send()


class Conversation:
    """One realtime connection: what was typed, the answer playing, and the voice detector."""

    def __init__(self, ws, model, tok, speaks, chat, rate, pace, clock, max_frames=200):
        self.ws, self.model, self.tok, self.speaks, self.chat = ws, model, tok, speaks, chat
        self.rate, self.pace, self.clock, self.max_frames = rate, pace, clock, max_frames
        self.speak, self.text, self.turn, self.vad = False, "", None, EnergyVAD()

    def interrupt(self):
        """Stop the answer that is playing, if any."""
        if self.turn:
            self.turn.interrupt(self.clock)

    async def start_turn(self):
        """Answer the typed text, interrupting any answer still playing."""
        self.interrupt()
        prompt, self.text = self.text.strip(), ""
        if not prompt:
            await self.ws.send_json({"type": "error", "code": "empty", "message": "nothing typed"})
            return
        self.turn = Turn(asyncio.get_running_loop(), self.model, self.tok, prompt, self.speak,
                         self.chat, max_frames=self.max_frames)
        asyncio.ensure_future(send_turn(self.ws, self.turn, self.rate, self.pace, self.clock))

    async def on_audio(self, data):
        """Feed microphone audio (16-bit PCM, 16 kHz) to the voice detector."""
        for db in frame_db(torch.as_tensor(from_pcm16(data)), 16000, 20).tolist():
            event = self.vad.update(db)
            if event == "start":
                await self.ws.send_json({"type": "vad", "state": "speech_start"})
                self.interrupt()  # barge-in
            elif event == "end":
                await self.ws.send_json({"type": "vad", "state": "speech_end"})
                if self.text.strip():
                    await self.start_turn()
                else:
                    await self.ws.send_json({"type": "error", "code": "no_asr",
                                             "message": "this model reads text: please type"})


async def on_message(self, data):
    """Handle one JSON message from the client."""
    if data["type"] == "session.start":
        if data.get("voice", "tone") not in VOICES:
            await self.ws.send_json({"type": "error", "code": "voice",
                                     "message": f"built-in voices only: {', '.join(VOICES)}"})
        self.speak = self.speaks and data.get("speak", False)
    elif data["type"] == "input.text":
        self.text += data["text"]
    elif data["type"] == "input.end":
        await self.start_turn()
    elif data["type"] == "interrupt":
        self.interrupt()
    elif data["type"] == "input.image":
        await self.ws.send_json({"type": "error", "code": "image",
                                 "message": "this server's models read text only"})


Conversation.on_message = on_message


def realtime_handler(model, tok, speaks, chat, rate, pace, clock, max_frames, WebSocket,
                     Disconnect):
    """The /v1/realtime endpoint: listen, detect speech, answer, and stop on barge-in."""

    async def realtime(ws: WebSocket):
        """One conversation over a WebSocket."""
        await ws.accept()
        talk = Conversation(ws, model, tok, speaks, chat, rate, pace, clock, max_frames)
        try:
            while (message := await ws.receive())["type"] != "websocket.disconnect":
                if message.get("bytes") is not None:
                    await talk.on_audio(message["bytes"])
                else:
                    await talk.on_message(json.loads(message["text"]))
        except Disconnect:
            pass
        talk.interrupt()

    return realtime
