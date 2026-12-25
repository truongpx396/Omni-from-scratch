# GENERATED from chapters/ch15_video/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch15_video (see its README for the explanation)."""

def interleave(frame_times, audio_times, chunk=2.0, rows=1, cols=1):
    """A layout with each chunk's frames, then its sound tokens, in time order."""
    last = max(frame_times + audio_times + [0.0])
    layout = []
    for k in range(int(last // chunk) + 1):
        lo, hi = k * chunk, (k + 1) * chunk
        layout += [("frame", t, rows, cols) for t in frame_times if lo <= t < hi]
        sounds = [t for t in audio_times if lo <= t < hi]
        layout += [("audio", sounds)] if sounds else []
    return layout


def layout_tokens(layout):
    """The placeholder name of every token in a layout: 'video', 'audio' or 'text'."""
    names = {"frame": "video", "audio": "audio", "text": "text"}
    out = []
    for item in layout:
        count = item[2] * item[3] if item[0] == "frame" else len(item[1]) if item[0] == "audio" \
            else item[1]
        out += [names[item[0]]] * count
    return out
