# GENERATED from chapters/ch17_speech_out/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch17_speech_out (see its README for the explanation)."""

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.audio.delay_pattern import build_delay
from omni.core.device import DEVICE
from omni.nn.modern.model import ModernBlock, ModernConfig
from omni.nn.modern.rmsnorm import RMSNorm


class Talker(nn.Module):
    """Writes K codec codes per step, reading the Thinker's hidden states first."""

    def __init__(self, d_thinker, n_codebooks=4, codebook_size=256, d_model=128, n_layers=2,
                 n_heads=4):
        super().__init__()
        self.K, self.V = n_codebooks, codebook_size
        self.pad, self.start, self.end = codebook_size, codebook_size + 1, codebook_size + 2
        self.cond = nn.Linear(d_thinker, d_model)
        self.embed = nn.ModuleList(nn.Embedding(codebook_size + 3, d_model)
                                   for _ in range(n_codebooks))
        c = ModernConfig(vocab_size=1, d_model=d_model, n_layers=n_layers, n_heads=n_heads)
        self.blocks = nn.ModuleList(ModernBlock(c) for _ in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.heads = nn.ModuleList(nn.Linear(d_model, codebook_size + 3)
                                   for _ in range(n_codebooks))

    def forward(self, cond, steps):
        """cond (B, N, d_thinker), steps (B, K, S) -> logits (B, K, S, codebook_size + 3)."""
        x = torch.cat([self.cond(cond),
                       sum(e(steps[:, k]) for k, e in enumerate(self.embed))], dim=1)
        for block in self.blocks:
            x, _, _ = block(x)
        h = self.norm(x[:, cond.shape[1]:])
        return torch.stack([head(h) for head in self.heads], dim=1)


def talker_targets(self, codes):
    """(K, T) codes -> (K, T + K) delayed targets: the frames, then end on codebook 0."""
    closing = torch.full((self.K, 1), self.pad, dtype=codes.dtype)
    closing[0] = self.end
    return build_delay(torch.cat([codes, closing], dim=1), self.pad)


Talker.targets = talker_targets


class ThinkerTalker(nn.Module):
    """A frozen Thinker (Chapter 06's model) and a Talker that speaks its answers."""

    def __init__(self, thinker, talker, pad_id, cond_len=16):
        super().__init__()
        self.thinker, self.talker, self.pad_id, self.cond_len = thinker, talker, pad_id, cond_len
        for p in thinker.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def hidden(self, ids):
        """Thinker hidden states (B, cond_len, d) for answer ids, left-padded to cond_len."""
        ids = [[self.pad_id] * (self.cond_len - len(x)) + x[-self.cond_len:] for x in ids]
        ids = torch.tensor(ids, device=next(self.parameters()).device)
        x = self.thinker.tok_emb(ids)
        for block in self.thinker.blocks:
            x, _, _ = block(x)
        return self.thinker.norm(x)

    def forward(self, batch, targets=None):
        """batch {"cond", "steps"} -> (logits, cross-entropy over all K codebooks or None)."""
        logits = self.talker(batch["cond"], batch["steps"])
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.flatten(0, 2), targets.flatten(), ignore_index=-100)


class SpokenAnswers:
    """Batches for Chapter 05's loop: ({"cond", "steps"}, delayed targets) for random answers."""

    def __init__(self, model, tok, codec, answers, seed=0):
        self.model, self.tok, self.codec, self.answers = model, tok, codec, answers
        self.rng, self.cache, self.meta = random.Random(seed), {}, {}

    def codes(self, text):
        """The codec's codes (K, T) for text spoken by the built-in voice (cached)."""
        from omni.data.multimodal.synth_speech import speak
        if text not in self.cache:
            hop = round(self.codec.sample_rate / self.codec.frame_rate)
            wav = torch.as_tensor(speak(text, self.codec.sample_rate, hop=hop))[None]
            wav = wav.to(next(self.codec.parameters()).device)  # encode where the codec lives
            with torch.no_grad():
                self.cache[text] = self.codec.encode(wav)[0, :self.model.talker.K].cpu()
        return self.cache[text]

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """Random answers (training) or a fixed list (validation)."""
        rng = self.rng if split == "train" else random.Random(10**6)
        texts = [self.answers(rng) for _ in range(batch_size)]
        talker = self.model.talker
        rows = [talker.targets(self.codes(t)) for t in texts]
        width = max(r.shape[1] for r in rows)
        targets = torch.full((batch_size, talker.K, width), -100)
        steps = torch.full((batch_size, talker.K, width), talker.pad)
        for i, row in enumerate(rows):
            targets[i, :, :row.shape[1]] = row
            steps[i, :, 0], steps[i, :, 1:row.shape[1]] = talker.start, row[:, :-1]
        cond = self.model.hidden([self.tok.encode(t) for t in texts])
        return {"cond": cond, "steps": steps.to(device)}, targets.to(device)


def load_codec(spec, root_cfg):
    """A codec from 'scratch:<checkpoint folder>' (Chapter 16) or 'reused:speech_codec' (Mimi)."""
    from omni.core.checkpoint import load_checkpoint
    from omni.core.config import load_config
    from omni.tokenizers.codec_scratch import SpeechCodec
    if spec == "reused:speech_codec":
        from omni.tokenizers.reused_mimi import load_mimi
        return load_mimi(root_cfg.talker.n_codebooks)
    folder = root_cfg.resolve(spec.removeprefix("scratch:"))
    c = load_config(folder / "config.resolved.toml").codec
    codec = SpeechCodec(c.width, c.dim, c.n_codebooks, c.codebook_size, tuple(c.strides),
                        c.sample_rate)
    load_checkpoint(folder, codec, restore_rng=False)
    return codec.eval()


def codebook_size(codec):
    """Entries per codebook of a scratch codec or of Mimi."""
    return 2048 if not hasattr(codec, "rvq") else len(codec.rvq.layers[0].codebook)


def train_talker(cfg, codec=None, resume=None, hooks=None, device=DEVICE):
    """Train a Talker on spoken answers; return (model, tok, codec, data, summary)."""
    import shutil

    from omni.core.logging import make_run_dir
    from omni.core.seed import seed_everything
    from omni.data.multimodal.synth_speech import instruction_pair
    from omni.nn.modern.model import ModernGPT
    from omni.tokenizers.bpe import BPETokenizer
    from omni.train.loop import train
    from omni.vision.vlm import load_weights, resolve_checkpoint

    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    codec = codec or load_codec(cfg.talker.codec, cfg)
    answer = lambda rng: instruction_pair(rng)[1]  # noqa: E731
    if cfg.train.init_from:
        folder = resolve_checkpoint(cfg.train.init_from)
        tok = BPETokenizer.load(folder / "tokenizer.json")
    else:
        tok = BPETokenizer.train("\n".join(answer(random.Random(i)) for i in range(3000)),
                                 cfg.model.vocab_size)
    tok.save(run_dir / "tokenizer.json")
    cfg.model.vocab_size = tok.vocab_size
    thinker = ModernGPT(ModernConfig.from_config(cfg))
    if cfg.train.init_from:  # a language model, or the language model inside a speech-in model
        from safetensors import safe_open
        with safe_open(str(folder / "model.safetensors"), "pt") as f:
            prefix = "lm." if any(k.startswith("lm.") for k in f.keys()) else ""
        load_weights(thinker, folder, prefix)
    t = cfg.talker
    talker = Talker(cfg.model.d_model, t.n_codebooks, codebook_size(codec), t.d_model,
                    t.n_layers, t.n_heads)
    model = ThinkerTalker(thinker, talker, tok.special["<|pad|>"], t.cond_len)
    data = SpokenAnswers(model, tok, codec, answer, cfg.run.seed)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    return model, tok, codec, data, summary


def speech_accuracy(model, tok, data, texts):
    """(share of answers spoken frame-exact, share of codes right) for texts, greedy decoding."""
    from omni.audio.streaming import generate_offline
    exact, right, total = 0, 0, 0
    for text in texts:
        want, got = data.codes(text), generate_offline(model, tok.encode(text)).cpu()
        n = min(want.shape[1], got.shape[1])
        exact += int(want.shape == got.shape and torch.equal(want, got))
        right += int((want[:, :n] == got[:, :n]).sum())
        total += want.numel()
    return exact / len(texts), right / total
