"""Reference checks for Chapter 15: sampling, time-aligned positions, interleaving and clips."""

import numpy as np
import pytest
import torch

from omni.data.multimodal.collate import IGNORE
from omni.data.multimodal.video_text import (
    av_layout,
    build_av_example,
    clip_questions,
    collate_av,
    make_clip,
)
from omni.nn.modern.mrope import TICKS_PER_SECOND, layout_positions, mrope_angles
from omni.nn.modern.rope import rope_cache
from omni.tokenizers.bpe import BPETokenizer
from omni.video.decode import read_video
from omni.video.interleave import interleave, layout_tokens
from omni.video.sampling import sample_frames, sample_times, tokens_per_minute


def test_sample_times_at_fps_and_spread_when_capped():
    assert sample_times(4.0, 2, 32) == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    assert sample_times(10.0, 2, 4) == [0.0, 2.5, 5.0, 7.5]  # capped: spread over the clip
    assert sample_times(0.2, 2, 8) == [0.0]  # always at least one frame


def test_sample_frames_returns_the_frame_on_screen():
    frames = np.arange(16).reshape(16, 1, 1, 1)  # frame i holds the number i; 4 fps, 4 seconds
    picked, times = sample_frames(frames, 4, target_fps=1, max_frames=10)
    assert times == [0.0, 1.0, 2.0, 3.0] and picked.flatten().tolist() == [0, 4, 8, 12]


def test_tokens_per_minute():
    assert tokens_per_minute(2, 49) == 5880 and tokens_per_minute(2, 49, 12.5) == 6630


def test_positions_for_two_frames_and_one_second_of_audio():
    """Hand-worked: 2 x 2 frames at 0 s and 0.5 s, 4 sound tokens over 1 s, then 2 text tokens."""
    layout = [("frame", 0.0, 2, 2), ("frame", 0.5, 2, 2), ("audio", [0.0, 0.25, 0.5, 0.75]),
              ("text", 2)]
    t, h, w = layout_positions(layout, start=3).tolist()
    assert TICKS_PER_SECOND == 25
    assert t == [3, 3, 3, 3, 15, 15, 15, 15, 3, 9, 15, 22, 23, 24]  # 0.25 s -> 6.25 -> 6
    assert h == [3, 3, 4, 4, 3, 3, 4, 4, 3, 9, 15, 22, 23, 24]
    assert w == [3, 4, 3, 4, 3, 4, 3, 4, 3, 9, 15, 22, 23, 24]


def test_mrope_on_text_equals_ordinary_rope_and_handles_batches():
    cos, sin = mrope_angles(layout_positions([("text", 12)]), 32)
    ref_cos, ref_sin = rope_cache(12, 32)
    assert torch.allclose(cos, ref_cos) and torch.allclose(sin, ref_sin)
    batch = torch.stack([layout_positions([("text", 12)])] * 3)
    assert mrope_angles(batch, 32)[0].shape == (3, 12, 16)


def test_mrope_rows_and_columns_rotate_different_pairs():
    a = layout_positions([("frame", 0.0, 2, 2)])  # time is the same for all four patches
    cos, _ = mrope_angles(a, 32, sections=(2, 1, 1))
    assert torch.equal(cos[0, :8], cos[3, :8])  # time pairs: equal
    assert not torch.equal(cos[0, 8:12], cos[2, 8:12])  # row pairs: patch 2 is on row 1
    assert torch.equal(cos[0, 8:12], cos[1, 8:12]) and not torch.equal(cos[0, 12:], cos[1, 12:])


def test_interleaving_orders_chunks_by_time():
    layout = interleave([0.0, 1.0, 2.0, 3.0], [0.5, 1.5, 2.5, 3.5], chunk=2.0)
    assert [(k[0], k[1]) for k in layout] == [("frame", 0.0), ("frame", 1.0), ("audio", [0.5, 1.5]),
                                              ("frame", 2.0), ("frame", 3.0), ("audio", [2.5, 3.5])]
    assert layout_tokens(interleave([0.0], [0.0, 0.5], rows=2, cols=2)) == ["video"] * 4 + \
        ["audio"] * 2


def test_clip_answers_follow_the_events():
    for seed in range(30):
        clip = make_clip(seed)
        colors, beeps = clip["events"]["colors"], clip["events"]["beeps"]
        qa = {x["q"]: x["a"] for x in clip["qa"]}
        assert qa == {x["q"]: x["a"] for x in clip_questions(clip["events"]["shape"], colors, beeps)}
        for beep in beeps:
            frame = clip["frames"][int(beep["time"] * clip["fps"])]
            assert qa[f"what color was it during the {beep['pitch']} beep?"] == colors[int(beep["time"])]
            assert (frame != 245).any()  # the shape is on screen
        assert int(beeps[0]["time"]) != int(beeps[1]["time"])


def test_av_example_labels_and_positions_line_up():
    clip = make_clip(1)
    tok = BPETokenizer.train(" ".join(q["q"] + " " + q["a"] for q in clip["qa"]) * 20, 280)
    frames, layout = av_layout(clip, 2, 8, 2, 10)
    assert frames.shape[0] == 8 and len(layout_tokens(layout)) == 8 * 4 + 10
    ids, labels, positions = build_av_example(tok, layout, "which beep came first?", "low")
    assert len(ids) == len(labels) == positions.shape[1]
    learned = [t for t in labels if t != IGNORE]
    assert learned == tok.encode(" low") + [tok.special["<|eos|>"]]
    padded = collate_av([(ids, labels, positions), (ids[:-3], labels[:-3], positions[:, :-3])],
                        tok.special["<|pad|>"])[2]
    assert (padded[1, :, -3:] == positions[:, -4:-3] + torch.tensor([1, 2, 3])).all()


def test_read_video_from_npz(tmp_path):
    frames = np.random.default_rng(0).integers(0, 255, (5, 4, 4, 3), dtype=np.uint8)
    np.savez_compressed(tmp_path / "c.npz", frames=frames, fps=10)
    got, fps = read_video(tmp_path / "c.npz")
    assert fps == 10.0 and np.array_equal(got, frames)
    with pytest.raises((ImportError, Exception)):
        read_video(tmp_path / "missing.mp4")
