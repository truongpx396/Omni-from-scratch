# GENERATED from chapters/ch17_speech_out/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch17_speech_out (see its README for the explanation)."""

import torch

from omni.audio.delay_pattern import unbuild_delay


def pick(logits, temperature=0.0, generator=None):
    """One code per row of logits: the best (temperature 0) or a sample."""
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    if generator is not None and generator.device != probs.device:  # a seeded CPU generator
        return torch.multinomial(probs.to(generator.device), 1, generator=generator)[:, 0].to(
            probs.device)
    return torch.multinomial(probs, 1, generator=generator)[:, 0]


@torch.no_grad()
def talker_steps(model, ids, max_frames=200, temperature=0.0, generator=None):
    """Yield (step, the K codes written at that step, end frame or None) until the speech ends."""
    talker = model.talker
    K = talker.K
    cond = model.hidden([ids])
    steps, end = torch.full((1, K, 1), talker.start, device=cond.device), None
    allowed = torch.zeros(K, talker.V + 3, device=cond.device)
    allowed[:, talker.pad] = allowed[:, talker.start] = float("-inf")  # the pattern places these
    allowed[1:, talker.end] = float("-inf")  # only codebook 0 may end the speech
    for s in range(max_frames + K - 1):
        codes = pick(talker(cond, steps)[0, :, -1] + allowed, temperature, generator)
        if end is None and s >= 0 and codes[0] == talker.end:
            end = s  # frames 0 .. s-1 are the speech
        for k in range(K):  # padding wherever the pattern says so
            if s < k or (end is not None and s >= end + k and not (k == 0 and s == end)):
                codes[k] = talker.pad
        steps = torch.cat([steps, codes.view(1, K, 1)], dim=2)
        yield s, codes, end
        if end is not None and s >= end + K - 2:
            return


def stream_frames(model, ids, max_frames=200, temperature=0.0, generator=None):
    """Yield complete frames (K,) one at a time, as soon as each one is finished."""
    K, columns = model.talker.K, []
    for s, codes, end in talker_steps(model, ids, max_frames, temperature, generator):
        columns.append(codes)
        t = s - (K - 1)  # frame t got its last code at this step
        if t >= 0 and (end is None or t < end):
            yield torch.stack([columns[t + k][k] for k in range(K)])


def generate_offline(model, ids, max_frames=200, temperature=0.0, generator=None):
    """All frames at once (K, T): collect every step, then undo the delay pattern."""
    columns, end = [], None
    for _, codes, step_end in talker_steps(model, ids, max_frames, temperature, generator):
        columns.append(codes)
        end = step_end
    grid = torch.stack(columns, dim=1)
    frames = unbuild_delay(grid) if grid.shape[1] >= model.talker.K else grid[:, :0]
    return frames[:, :end] if end is not None else frames


def stream_audio(model, codec, ids, chunk_frames=2, **kwargs):
    """Yield waveform chunks: every chunk_frames frames, decode and send what is new."""
    frames, sent = [], 0

    def decoded():
        """The waveform of all frames so far, on the CPU (it goes to a speaker or a file)."""
        device = next(codec.parameters()).device
        with torch.no_grad():
            return codec.decode(torch.stack(frames, dim=1)[None].to(device))[0].cpu()

    for frame in stream_frames(model, ids, **kwargs):
        frames.append(frame)
        if len(frames) % chunk_frames == 0:
            wav = decoded()
            yield wav[sent:]
            sent = len(wav)
    if frames and len(frames) % chunk_frames:
        yield decoded()[sent:]
