# GENERATED from chapters/ch18_duplex/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch18_duplex (see its README for the explanation)."""

import torch


def frame_db(wave, rate=16000, frame_ms=20):
    """Loudness of each frame in decibels: 20 log10 of the root mean square."""
    n = int(rate * frame_ms / 1000)
    wave = torch.as_tensor(wave, dtype=torch.float32)
    frames = wave[: len(wave) // n * n].view(-1, n)
    return 20 * torch.log10(frames.pow(2).mean(1).sqrt() + 1e-10)


class EnergyVAD:
    """Speech detection on frame loudness, with hysteresis, a minimum length and a hangover."""

    def __init__(self, start_db=-30.0, stop_db=-40.0, min_speech=3, hangover=10, frame_ms=20):
        self.start_db, self.stop_db, self.frame_ms = start_db, stop_db, frame_ms
        self.min_speech, self.hangover = min_speech, hangover
        self.speaking, self.loud, self.quiet = False, 0, 0

    def update(self, db):
        """Feed one frame's loudness; return 'start', 'end' or None."""
        if not self.speaking:
            self.loud = self.loud + 1 if db > self.start_db else 0
            if self.loud >= self.min_speech:
                self.speaking, self.quiet = True, 0
                return "start"
        else:
            self.quiet = self.quiet + 1 if db < self.stop_db else 0
            if self.quiet >= self.hangover:
                self.speaking, self.loud = False, 0
                return "end"
        return None


def segments(self, wave, rate=16000):
    """(start, end) seconds of the speech in wave, corrected for the detection delay."""
    frame, out, start = self.frame_ms / 1000, [], None
    for i, db in enumerate(frame_db(wave, rate, self.frame_ms).tolist()):
        event = self.update(db)
        if event == "start":
            start = (i - self.min_speech + 1) * frame
        elif event == "end":
            out.append((round(start, 2), round((i - self.hangover + 1) * frame, 2)))
    return out + ([(round(start, 2), round(len(wave) / rate, 2))] if self.speaking else [])


EnergyVAD.segments = segments
