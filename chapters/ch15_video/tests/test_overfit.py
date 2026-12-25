"""Overfit test: the audio-visual model memorizes 4 clip-question-answer triples."""

from pathlib import Path

import torch

from omni.core.config import load_config
from omni.data.multimodal.audio_text import batch_features
from omni.data.multimodal.collate import to_images
from omni.data.multimodal.video_text import av_layout, build_av_example, collate_av, make_clip
from omni.tokenizers.bpe import BPETokenizer
from omni.video.avlm import av_answer, build_av_model

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke.toml"


def test_av_model_memorizes_four_triples():
    torch.manual_seed(0)
    cfg = load_config(SMOKE)
    clips = [make_clip(i) for i in range(4)]
    triples = [(c, c["qa"][4]["q"], c["qa"][4]["a"]) for c in clips]  # color during the high beep
    tok = BPETokenizer.train(" ".join(q + " " + a for _, q, a in triples) * 20, 280)
    model = build_av_model(cfg, tok)
    mel = batch_features([c["audio"] for c in clips], cfg.audio.window_seconds)[0]
    n_audio = model.connectors["audio"].n_tokens_for(mel)
    examples, videos = [], []
    for clip, q, a in triples:
        frames, layout = av_layout(clip, cfg.video.fps, cfg.video.max_frames, 2, n_audio)
        examples.append(build_av_example(tok, layout, q, a))
        videos.append(to_images(list(frames), cfg.vision.image_size))
    ids, labels, positions = collate_av(examples, tok.special["<|pad|>"])
    batch = {"input_ids": ids, "positions": positions, "video": torch.stack(videos), "audio": mel}
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        loss = model(batch, labels)[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < 0.05
    assert all(av_answer(model, tok, c, q, cfg) == a for c, q, a in triples)
