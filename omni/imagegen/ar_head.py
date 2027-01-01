# GENERATED from chapters/ch19_imagegen/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch19_imagegen (see its README for the explanation)."""

import random

import torch
import torch.nn.functional as F

from omni.core.device import DEVICE


class CaptionedCodes:
    """Batches for a code language model: caption, <|image|>, then the scene's VQ codes."""

    def __init__(self, tok, vq, seed=0):
        from omni.data.multimodal.collate import to_images
        from omni.data.multimodal.image_text import make_scene
        self.tok, self.vq, self.to_images, self.make_scene = tok, vq, to_images, make_scene
        self.rng, self.offset = random.Random(seed), tok.vocab_size  # code c is token offset + c

    def prompt(self, caption):
        """Token ids of a caption followed by <|image|>."""
        return self.tok.encode(caption) + [self.tok.special["<|image|>"]]

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """(ids, labels): captions left-padded to one length, then 256 codes; loss on codes only."""
        seeds = ([self.rng.randrange(10**6) for _ in range(batch_size)] if split == "train"
                 else [10**6 + i for i in range(batch_size)])
        scenes = [self.make_scene(s) for s in seeds]
        images = self.to_images([s["image"] for s in scenes], 64)
        with torch.no_grad():  # encode where the VQ is (it moves with the model it belongs to)
            codes = self.vq.encode(images.to(next(self.vq.parameters()).device))[1].cpu()
        codes = codes.flatten(1) + self.offset
        prompts = [self.prompt(s["caption"]) for s in scenes]
        width = max(map(len, prompts))
        ids = torch.full((batch_size, width + codes.shape[1]), self.tok.special["<|pad|>"])
        labels = torch.full_like(ids, -100)
        for row, p in enumerate(prompts):
            ids[row, width - len(p):width], ids[row, width:] = torch.tensor(p), codes[row]
            labels[row, width - 1:-1] = codes[row]  # position t predicts token t + 1
        return ids[:, :-1].to(device), labels[:, :-1].to(device)


@torch.no_grad()
def generate_codes(lm, prompt, n_codes, offset, codebook, temperature=1.0, generator=None):
    """Sample n_codes VQ indices (0 .. codebook - 1) after a prompt (token ids)."""
    device = next(lm.parameters()).device
    cache, codes = lm.new_cache(), []
    logits = lm(torch.tensor([prompt], device=device), cache=cache)[0]
    for _ in range(n_codes):
        scores = logits[0, -1, offset:offset + codebook] / max(temperature, 1e-6)
        if generator is not None:  # a seeded generator: sample on its device (usually the CPU)
            scores = scores.to(generator.device)
        code = (int(scores.argmax()) if temperature == 0 else
                int(torch.multinomial(F.softmax(scores, -1), 1, generator=generator)))
        codes.append(code)
        logits = lm(torch.tensor([[code + offset]], device=device), cache=cache)[0]
    return codes


def codes_to_images(vq, codes):
    """Lists of 256 codes -> images (B, 64, 64, 3) uint8, through Chapter 16's decoder."""
    side = int(len(codes[0]) ** 0.5)
    grid = torch.tensor(codes, device=next(vq.parameters()).device)  # decode where the VQ is
    with torch.no_grad():
        images = vq.decode(grid.view(-1, side, side))
    return ((images.permute(0, 2, 3, 1) + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
