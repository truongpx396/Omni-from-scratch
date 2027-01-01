# GENERATED from chapters/ch20_omni/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch20_omni (see its README for the explanation)."""

import random

from omni.core.device import DEVICE


class ModalitySampler:
    """Picks the modality of the next batch, keeping each close to its target share."""

    def __init__(self, weights):
        total = sum(weights.values())
        self.share = {k: v / total for k, v in weights.items()}
        self.count = {k: 0 for k in weights}

    def next(self):
        """The modality furthest behind its target share (ties: the first listed)."""
        n = sum(self.count.values()) + 1
        name = max(self.share, key=lambda k: self.share[k] * n - self.count[k])
        self.count[name] += 1
        return name


class MixedBatches:
    """Each call returns one batch from the modality the sampler picks."""

    def __init__(self, batchers, weights, seed=0):
        self.batchers, self.sampler = batchers, ModalitySampler(weights)
        self.rng, self.last = random.Random(seed), None

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """Training batches follow the sampler; validation batches pick a modality at random."""
        name = self.sampler.next() if split == "train" else self.rng.choice(list(self.batchers))
        self.last = name
        return self.batchers[name].get_batch(split, batch_size, seq_len, device)


class TextBatches:
    """Chapter 11's conversations as dict batches, so a multimodal model reads them."""

    def __init__(self, chat_data):
        self.chat = chat_data

    def get_batch(self, split, batch_size, seq_len, device=DEVICE):
        """({"input_ids"}, labels)."""
        x, y = self.chat.get_batch(split, batch_size, seq_len, device)
        return {"input_ids": x}, y


CARDS = {  # dataset card -> (modality, data source)
    "ifeval-mini-dialogues": ("text", "task:ifeval-mini"),
    "shapes-synthetic": ("image", "synthetic:shapes"),
    "tone-speech-synthetic": ("audio", "synthetic:commands"),
    "av-shapes-synthetic": ("video", "synthetic:av-shapes"),
    "smoltalk-en": ("text", "data/smoltalk/train.jsonl"),
    "captions-open": ("image", "data/captions_open/annotations.jsonl"),
    "librispeech": ("audio", "data/librispeech/train.jsonl"),
    "mls-es": ("audio", "data/mls_es/train.jsonl"),  # Chapter 24's Spanish add-on
}


def card_source(card):
    """(modality, data source) of a dataset card in a data.mixture entry."""
    if card not in CARDS:
        raise ValueError(f"no data source for card {card!r}; add it to CARDS ({sorted(CARDS)})")
    return CARDS[card]


def batcher(name, source, cfg, tok, thinker):
    """The batcher of one modality, from Chapters 11 (text) and 13 to 15."""
    from omni.data.multimodal.audio_text import AudioTextBatches
    from omni.data.multimodal.collate import ImageTextBatches
    from omni.data.multimodal.video_text import VideoTextBatches
    from omni.train.sft import ChatData

    c, seed = thinker.connectors, cfg.run.seed
    if name == "text":
        return TextBatches(ChatData(tok, source, seed=seed))
    if name == "image":
        return ImageTextBatches(source, tok, c["image"].n_tokens, cfg.vision.image_size, seed=seed)
    if name == "audio":
        return AudioTextBatches(source, "lm", tok, c["audio"].n_tokens_for, seed,
                                cfg.audio.window_seconds)
    grid = int(c["video"].frames.n_tokens ** 0.5)
    return VideoTextBatches(source, tok, grid, c["audio"].n_tokens_for, cfg, seed)


def batchers_for(cfg, tok, thinker):
    """({modality: batcher}, {modality: weight}) from cfg.data.mixture."""
    batchers, weights = {}, {}
    for entry in cfg.data.mixture:
        name, source = card_source(entry["card"])
        if not source.startswith(("task:", "synthetic:")):
            source = str(cfg.resolve(source))
        batchers[name], weights[name] = batcher(name, source, cfg, tok, thinker), entry["weight"]
    return batchers, weights


def omni_scores(thinker, tok, cfg, n=20):
    """{text, image, speech WER, video} on held-out items (seeds from 10,000,000 up)."""
    from omni.audio.speech_lm import speech_wer
    from omni.data.multimodal.audio_text import synthetic
    from omni.data.multimodal.image_text import make_scene
    from omni.data.multimodal.video_text import make_clip
    from omni.train.sft import task_score
    from omni.video.avlm import av_accuracy
    from omni.vision.vlm import vqa_accuracy

    thinker.eval()
    held = range(10**7, 10**7 + n)
    scores = {"text": task_score(thinker.lm, tok, "ifeval-mini", n)[0],
              "image": vqa_accuracy(thinker, tok, [make_scene(i) for i in held],
                                    cfg.vision.image_size),
              "speech_wer": speech_wer(thinker, tok, [synthetic("synthetic:commands", i)
                                                      for i in held], cfg.audio.window_seconds)[0],
              "video": av_accuracy(thinker, tok, [make_clip(i) for i in held], cfg)["all"]}
    thinker.train()
    return scores


def train_omni(cfg, resume=None, hooks=None, device=DEVICE):
    """Stage S3: one tokenizer, one Thinker, balanced batches; returns 4 things."""
    from omni.core.logging import make_run_dir
    from omni.core.seed import seed_everything
    from omni.omni_model.assemble import assemble, omni_corpus
    from omni.tokenizers.bpe import BPETokenizer
    from omni.train.loop import train

    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    if cfg.data.tokenizer:  # a shared tokenizer, such as the speedrun's stage S0
        tok = BPETokenizer.load(cfg.resolve(cfg.data.tokenizer))
    else:
        tok = BPETokenizer.train(omni_corpus(), cfg.model.vocab_size)
    thinker = assemble(cfg, tok)
    batchers, weights = batchers_for(cfg, tok, thinker)
    data = MixedBatches(batchers, weights, cfg.run.seed)
    summary = train(thinker, data, cfg, hooks, run_dir, resume, device)
    tok.save(run_dir / "checkpoints" / "last" / "tokenizer.json")
    return thinker, tok, data, summary
