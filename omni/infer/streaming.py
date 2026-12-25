# GENERATED from chapters/ch23_inference_serving/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch23_inference_serving (see its README for the explanation)."""

import time

import torch

from omni.audio.streaming import stream_audio
from omni.train.chat_template import encode_chat


@torch.no_grad()
def text_tokens(model, tok, prompt, max_new_tokens=32, chat=False):
    """Yield the greedy answer's text, one token at a time, with the key-value cache."""
    ids = (encode_chat(tok, [{"role": "user", "content": prompt}], True)[0] if chat
           else tok.encode(prompt) or [tok.special["<|eos|>"]])
    stops = {tok.special["<|eos|>"], tok.special["<|im_end|>"]}
    device, cache, out, shown = next(model.parameters()).device, model.new_cache(), [], ""
    logits, _ = model(torch.tensor([ids], device=device), cache=cache)
    for _ in range(max_new_tokens):
        token = int(logits[0, -1].argmax())
        if token in stops:
            return
        out.append(token)
        text = tok.decode(out).rstrip("\ufffd")  # hold back half of a multi-byte character
        if text != shown:
            yield text[len(shown):]
            shown = text
        logits, _ = model(torch.tensor([[token]], device=device), cache=cache)


def stream_turn(model, tok, prompt, speak=False, max_new_tokens=32, chat=False,
                stop=lambda: False, clock=time.perf_counter, max_frames=200):
    """Yield ("text.delta", str), then ("audio.delta", samples), then ("turn.done", latency)."""
    start, first_token, first_audio, words = clock(), None, None, []
    thinker = model.thinker if speak else model
    for piece in text_tokens(thinker, tok, prompt, max_new_tokens, chat):
        if stop():
            break
        first_token = first_token if first_token is not None else clock() - start
        words.append(piece)
        yield "text.delta", piece
    interrupted = stop()
    if speak and not interrupted:
        answer = "".join(words).strip() or prompt
        for chunk in stream_audio(model, model.codec, tok.encode(answer), max_frames=max_frames):
            if stop():
                interrupted = True
                break
            first_audio = first_audio if first_audio is not None else clock() - start
            yield "audio.delta", chunk.numpy()
    ms = {"first_token": None if first_token is None else 1000 * first_token,
          "first_audio": None if first_audio is None else 1000 * first_audio}
    yield "turn.done", {"latency_ms": ms, "interrupted": interrupted}
