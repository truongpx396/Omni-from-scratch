# GENERATED from chapters/ch18_duplex/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch18_duplex (see its README for the explanation)."""

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.core.device import DEVICE
from omni.data.multimodal.synth_duplex import NO_WORD, WORDS, make_dialogue
from omni.nn.modern.model import ModernBlock, ModernConfig
from omni.nn.modern.rmsnorm import RMSNorm


class DuplexModel(nn.Module):
    """Reads the user's frame, its own last frame and last word; writes its next frame and word."""

    def __init__(self, n_codebooks=2, codebook_size=256, d_model=128, n_layers=3, n_heads=4):
        super().__init__()
        self.K, self.V = n_codebooks, codebook_size
        self.user = nn.ModuleList(nn.Embedding(codebook_size, d_model) for _ in range(n_codebooks))
        self.own = nn.ModuleList(nn.Embedding(codebook_size + 1, d_model)  # + a start code
                                 for _ in range(n_codebooks))
        self.word = nn.Embedding(NO_WORD + 2, d_model)  # + a start token
        c = ModernConfig(vocab_size=1, d_model=d_model, n_layers=n_layers, n_heads=n_heads)
        self.blocks = nn.ModuleList(ModernBlock(c) for _ in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.code_heads = nn.ModuleList(nn.Linear(d_model, codebook_size)
                                        for _ in range(n_codebooks))
        self.word_head = nn.Linear(d_model, NO_WORD + 1)


def duplex_forward(self, batch, targets=None):
    """batch {"user" (B,K,T), "own" (B,K,T) shifted, "words" (B,T) shifted} -> logits, loss."""
    x = (sum(e(batch["user"][:, k]) for k, e in enumerate(self.user))
         + sum(e(batch["own"][:, k]) for k, e in enumerate(self.own))
         + self.word(batch["words"]))
    for block in self.blocks:
        x, _, _ = block(x)
    h = self.norm(x)
    codes = torch.stack([head(h) for head in self.code_heads], dim=1)  # (B, K, T, V)
    words = self.word_head(h)
    if targets is None:
        return (codes, words), None
    loss = (F.cross_entropy(codes.flatten(0, 2), targets["codes"].flatten())
            + F.cross_entropy(words.flatten(0, 1), targets["words"].flatten()))
    return (codes, words), loss


DuplexModel.forward = duplex_forward


class DuplexBatches:
    """Dialogue batches: ({"user", "own", "words"}, {"codes", "words"})."""

    def __init__(self, codec, n_codebooks, seed=0):
        self.codec, self.K, self.rng, self.meta = codec, n_codebooks, random.Random(seed), {}

    @torch.no_grad()
    def encode(self, tracks):
        """(B, samples) tracks -> codes (B, K, frames) on the CPU; the codec runs where it is."""
        device = next(self.codec.parameters()).device
        return self.codec.encode(torch.as_tensor(tracks).to(device))[:, :self.K].cpu()

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """Random dialogues (training) or a fixed set (validation)."""
        import numpy as np
        rng = self.rng if split == "train" else random.Random(10**6)
        dialogues = [make_dialogue(rng.randrange(10**6)) for _ in range(batch_size)]
        user = self.encode(np.stack([d["user"] for d in dialogues]))
        own = self.encode(np.stack([d["model"] for d in dialogues]))
        words = torch.tensor([d["text"] for d in dialogues])
        start = torch.full((batch_size, self.K, 1), self.codec_size())
        batch = {"user": user, "own": torch.cat([start, own[:, :, :-1]], dim=2),
                 "words": torch.cat([torch.full((batch_size, 1), NO_WORD + 1), words[:, :-1]], 1)}
        targets = {"codes": own, "words": words}
        return ({k: v.to(device) for k, v in batch.items()},
                {k: v.to(device) for k, v in targets.items()})

    def codec_size(self):
        """Entries per codebook: the start code is the next number."""
        return len(self.codec.rvq.layers[0].codebook)


def train_duplex(cfg, codec, resume=None, hooks=None, device=DEVICE):
    """Train a full-duplex model on generated dialogues; return (model, data, summary)."""
    from omni.core.logging import make_run_dir
    from omni.core.seed import seed_everything
    from omni.train.loop import train

    seed_everything(cfg.run.seed)
    t = cfg.talker
    codec.to(device)  # every batch is encoded fresh: on a GPU this is most of the speed-up
    data = DuplexBatches(codec, t.n_codebooks, cfg.run.seed)
    model = DuplexModel(t.n_codebooks, data.codec_size(), t.d_model, t.n_layers, t.n_heads)
    return model, data, train(model, data, cfg, hooks, make_run_dir(cfg), resume, device)


@torch.no_grad()
def run_live(model, user_codes):
    """Run the model frame by frame on the user's codes (K, T); return its codes and words."""
    model.eval()
    device = next(model.parameters()).device  # the inputs go where the model is
    user_codes = user_codes.to(device)
    K, T = user_codes.shape
    own = torch.full((1, K, 1), model.V, device=device)
    words = torch.full((1, 1), NO_WORD + 1, device=device)
    for t in range(T):
        (codes, word), _ = model({"user": user_codes[None, :, :t + 1], "own": own, "words": words})
        own = torch.cat([own, codes[0, :, -1].argmax(-1).view(1, K, 1)], dim=2)
        words = torch.cat([words, word[0, -1].argmax().view(1, 1)], dim=1)
    return own[0, :, 1:].cpu(), words[0, 1:].tolist()


def duplex_scores(model, data, seeds):
    """{"replies right", "stop frames" (one per cut), "answer frames" (one per reply)}."""
    import numpy as np
    right = total = 0
    stops, answers = [], []
    for seed in seeds:
        d = make_dialogue(seed)
        codes, words = run_live(model, data.encode(np.stack([d["user"]]))[0])
        said = [WORDS[w] for w in words if w != NO_WORD]
        wanted = [turn["reply"] for turn in d["turns"]]
        right += sum(a == b for a, b in zip(said, wanted, strict=False))
        total += len(wanted)
        starts = [i for i, w in enumerate(words) if w != NO_WORD]
        answers += [s - t["model_start"] for s, t in zip(starts, d["turns"], strict=False)]
        if d["cut"] is not None:
            target = data.encode(np.stack([d["model"]]))[0]
            matched = [i for i in range(d["cut"], codes.shape[1])
                       if codes[0, i] == target[0, i]]
            stops.append(matched[0] - d["cut"] if matched else None)
    return {"replies right": right / total, "stop frames": stops, "answer frames": answers}
