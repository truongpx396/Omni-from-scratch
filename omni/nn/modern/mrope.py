# GENERATED from chapters/ch15_video/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch15_video (see its README for the explanation)."""

import torch

TICKS_PER_SECOND = 25  # one time step per 40 ms, as in Qwen2.5-Omni


def mrope_angles(positions, head_dim, base=10000.0, sections=(2, 1, 1)):
    """(3, T) or (B, 3, T) time/row/column ids -> (cos, sin) of shape (..., T, head_dim // 2)."""
    half = head_dim // 2
    theta = 1.0 / base ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim)
    sizes = [half * s // sum(sections) for s in sections]
    sizes[0] += half - sum(sizes)  # pairs for time, rows and columns
    axis = torch.repeat_interleave(torch.arange(3, device=positions.device),
                                   torch.tensor(sizes, device=positions.device))
    chosen = positions.float().index_select(-2, axis)  # (..., half, T): each pair's own id
    angles = chosen.transpose(-1, -2) * theta
    return angles.cos(), angles.sin()


def layout_positions(layout, start=0):
    """(3, T) ids for a layout of ("text", n), ("frame", t, rows, cols), ("audio", times)."""
    ids, after = [], start  # `after`: where the next text token starts
    for item in layout:
        if item[0] == "text":
            ids += [(p, p, p) for p in range(after, after + item[1])]
            after += item[1]
        elif item[0] == "frame":
            _, seconds, rows, cols = item
            tick = start + round(seconds * TICKS_PER_SECOND)
            ids += [(tick, start + r, start + c) for r in range(rows) for c in range(cols)]
            after = max(after, tick + 1, start + max(rows, cols))
        else:  # audio: one token per given time
            for seconds in item[1]:
                tick = start + round(seconds * TICKS_PER_SECOND)
                ids.append((tick, tick, tick))
                after = max(after, tick + 1)
    return torch.tensor(ids, dtype=torch.long).T
