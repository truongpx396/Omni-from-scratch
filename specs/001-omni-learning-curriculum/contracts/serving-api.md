# Contract: Local Serving API (`omni serve`)

A minimal local server for the chapter 23 / capstone demo. Local use only: it binds to `127.0.0.1`
by default and has no authentication. A warning is printed if `--host 0.0.0.0` is used.

## HTTP

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/` | — | static demo page (HTML/JS: mic, camera/image upload, chat log, audio playback) |
| GET | `/health` | — | `{"status":"ok","model":"<run_id>","quant":"int8","device":"cuda"}` |
| POST | `/v1/chat` | `{"messages":[{"role":"user","content":[{"type":"text","text":"..."},{"type":"image","data":"<base64>"},{"type":"audio","data":"<base64 wav 16kHz>"}]}],"speak":true,"max_tokens":256}` | non-streaming: `{"text":"...","audio":"<base64 wav 24kHz>"|null,"usage":{...},"latency_ms":{...}}` |

## WebSocket `/v1/realtime` (streaming, half-duplex + barge-in)

Client → server messages (JSON, binary audio frames allowed):

| type | fields | meaning |
|---|---|---|
| `session.start` | `speak: bool`, `voice: str` (built-in voice id only) | begin session |
| `input.audio` | binary PCM16 mono 16 kHz, 80 ms chunks | streamed mic audio |
| `input.image` | `data` (base64) | attach image to the current turn |
| `input.text` | `text` | typed message |
| `input.end` | — | end of user turn (or server VAD decides) |
| `interrupt` | — | barge-in: stop current answer |

Server → client:

| type | fields | meaning |
|---|---|---|
| `vad` | `state: speech_start \| speech_end` | voice activity events |
| `transcript.delta` | `text` | streamed ASR of user speech (optional) |
| `text.delta` | `text` | streamed Thinker text |
| `audio.delta` | binary PCM16 mono 24 kHz (one 80 ms codec frame) | streamed Talker audio |
| `turn.done` | `latency_ms: {first_token, first_audio}` | end of answer |
| `error` | `code`, `message` | — |

## Guarantees

- `first_audio` is measured from `input.end` (or VAD speech_end) to the first `audio.delta`, and
  reported in `turn.done`. The target is < 1000 ms on the reference 24 GB GPU (SC-005).
- On `interrupt` or detected user speech during playback, the server stops sending `audio.delta`
  within 200 ms and starts a new turn.
- Voices: built-in synthetic voices only. There is no endpoint for uploading reference voices
  (FR-040).
- The full-duplex variant (`--duplex`, chapter 18 model) uses the same messages but accepts
  `input.audio` continuously while sending `audio.delta`.
