# GENERATED from chapters/ch17_speech_out/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch17_speech_out (see its README for the explanation)."""

import time


class LatencyMeter:
    """Milliseconds to the first chunk and to the end of a stream; the clock can be replaced."""

    def __init__(self, clock=time.perf_counter):
        self.clock = clock

    def measure(self, chunks):
        """Run the stream; return {"first_audio_ms", "total_ms", "chunks"}."""
        start, first, out = self.clock(), None, []
        for chunk in chunks:
            if first is None:
                first = self.clock()
            out.append(chunk)
        end = self.clock()
        first = end if first is None else first
        return {"first_audio_ms": (first - start) * 1000, "total_ms": (end - start) * 1000,
                "chunks": out}
