# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 20: Unified omni architecture and training curriculum
#
# **In one sentence:** you will assemble everything so far into one model that reads text,
# images, speech and video, and train it on all of them at once, in a planned order.
#
# **Everyday analogy:** an orchestra. Each section rehearses alone first; then the whole orchestra
# rehearses together, with the conductor deciding how much time each section gets.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Text] --> T[Thinker: Chapter 06's model]
#     B[Image] --> E1[Image connector, Chapter 13] --> T
#     C[Speech] --> E2[Audio connector, Chapter 14] --> T
#     D[Video + sound] --> E3[Frames via the image connector] --> T
#     D --> E2
#     T --> O[Text out; speech via the Talker, Chapter 17]
#     S[Sampler: shares per modality] -.-> T
#     classDef data fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A,B,C,D data
#     class T,E1,E2,E3,S model
#     class O out
# ```
#
# Chapters 13 to 15 each built a model for one modality. An omni model is one **Thinker** that
# takes them all: each connector writes its vectors into the placeholder tokens of a shared
# sequence, and one language model reads everything. Training it is mostly about order and
# balance: which parts learn when, and how much of each modality each step sees.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | weigh the omni design choices, assemble a Thinker with three connectors, try a mixture of transformers, plan a staged curriculum with freezing, balance modalities, and train jointly |
# | **You need** | Chapters 13, 14 and 15 (the connectors and their data), Chapter 11 (chat data) and Chapter 17 (the Talker) |
# | **Reading time** | about 90 minutes |
# | **Compute** | about 9 minutes on a laptop CPU. Full run: about 12 hours on one 24 GB GPU. |
# | **Tracks** | required for every track except the practitioner fast path |

# %% [markdown]
# ## Setup

# %%
import os
import random
import time

import torch

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short

# %% [markdown]
# ## 1. The design space
#
# Every omni model makes four choices. Our course takes the first option of each, because it builds
# on what each earlier chapter already trained; the others are where research is moving.
#
# | Choice | What we do | The alternative | Who does the alternative |
# |---|---|---|---|
# | How media enter | **adapters**: encoders + projectors into placeholder tokens | **native early fusion**: images and audio as discrete tokens in the vocabulary, one model from the start | Chameleon, Emu3 |
# | How speech leaves | a **separate Talker** reading the Thinker's states (Chapter 17) | **multi-stream** speech tokens next to text (Chapter 18), or speech tokens **interleaved** in the text stream | Moshi; GLM-4-Voice |
# | How images leave | a **flow head** on the backbone (Chapter 19) | **discrete** image tokens, written like words | Transfusion, `BAGEL`; Janus |
# | Shared or separate weights | **shared**: one set of weights for every modality | **mixture of transformers (MoT)**: modality-specific copies of some layers | Meta's MoT |
#
# Adapters reuse strong encoders and keep the language model's text skills safe; early fusion
# lets the model generate any modality the same way, but needs far more compute to train well.

# %% [markdown]
# ## 2. Which design for which budget?
#
# | Budget | Advice |
# |---|---|
# | A laptop or a free GPU | adapters on a small language model; train connectors first, then a short joint stage |
# | One 24 GB GPU for a day (the baseline tier) | the same, with reused encoders (SigLIP2, Whisper) and a separate Talker; this chapter's full config |
# | One node of 8 GPUs (the pro tier) | a mixture-of-experts Thinker with FSDP and expert parallelism (Chapter 10); add the flow head for images |
# | Hundreds of GPUs | early fusion or multi-stream speech become worth their training cost |
#
# The rule of thumb: spend compute on the language model first. A Thinker that reasons badly in text
# reasons badly about images and speech too.

# %% [markdown]
# ## 3. Assembling the Thinker
#
# The Thinker is Chapter 13's `MultimodalLM` with three connectors at once. The video connector
# reuses the image connector on every frame (Chapter 15), so images and video frames share one
# encoder. One more thing: audio-video batches carry Chapter 15's time-aligned positions. When a
# batch has them, the Thinker turns them into rotary angles; otherwise it uses ordinary positions.
# So one model reads all four kinds of batch. This becomes `omni/omni_model/thinker.py`.

# %% tags=["export=omni/omni_model/thinker.py"]
import copy

import torch
import torch.nn as nn

from omni.nn.modern.mrope import mrope_angles
from omni.vision.vlm import MultimodalLM

MODALITIES = ("text", "image", "audio", "video")


class OmniThinker(MultimodalLM):
    """A MultimodalLM for every modality; time-aligned rotary angles when a batch has them."""

    def modality_ids(self, input_ids):
        """(B, T): 0 for text tokens, else the index in MODALITIES of the placeholder's kind."""
        ids = torch.zeros_like(input_ids)
        for name, token in self.token_ids.items():
            ids[input_ids == token] = MODALITIES.index(name)
        return ids

    def forward(self, batch, targets=None, cache=None, rope=None):
        """Like MultimodalLM; audio-video batches carry "positions" (B, 3, T)."""
        for module in self.lm.modules():
            if isinstance(module, ModalityFFN):  # section 4's option: tell it each token's kind
                module.modality = self.modality_ids(batch["input_ids"])
        if "positions" in batch:
            c = self.lm.config
            rope = mrope_angles(batch["positions"], c.d_model // c.n_heads, c.rope_base)
        return super().forward(batch, targets, cache=cache, rope=rope)

# %% [markdown]
# `ModalityFFN` is section 4's option, defined here because the Thinker sets its modality ids.

# %% tags=["export=omni/omni_model/thinker.py"]


class ModalityFFN(nn.Module):
    """Mixture of transformers: one copy of a feed-forward layer per modality (section 4)."""

    def __init__(self, ffn, n=4):  # one copy for each of MODALITIES
        super().__init__()
        self.ffns, self.modality = nn.ModuleList(copy.deepcopy(ffn) for _ in range(n)), None

    def forward(self, x):
        """Each token goes through its own modality's copy."""
        if self.modality is None or self.modality.shape != x.shape[:2]:
            return self.ffns[0](x)  # no modality ids (or a cached step): the text copy
        out = torch.zeros_like(x)
        for m, ffn in enumerate(self.ffns):
            mask = self.modality == m
            if mask.any():
                out[mask] = ffn(x[mask])
        return out

# %% [markdown]
# `assemble` builds it from a config: Chapter 06's model sized by `[model]`, the image encoder by
# `[vision]` and the audio encoder by `[audio]`, each from scratch or from an earlier checkpoint.
# This becomes `omni/omni_model/assemble.py`.

# %% tags=["export=omni/omni_model/assemble.py"]
from omni.audio.speech_lm import AudioConnector, build_audio_encoder
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.omni_model.thinker import OmniThinker
from omni.video.avlm import VideoConnector
from omni.vision.vlm import ImageConnector, build_encoder, initialize


def assemble(cfg, tok, pretrained=True):
    """An OmniThinker: Chapter 06's model with image, audio and video connectors."""
    cfg.model.vocab_size = tok.vocab_size
    d = cfg.model.d_model
    image = ImageConnector(build_encoder(cfg.vision, pretrained), d, cfg.vision.projector,
                           cfg.vision.token_compress)
    audio = AudioConnector(build_audio_encoder(cfg.audio, pretrained), d, cfg.audio.frame_rate_hz)
    connectors = {"image": image, "audio": audio, "video": VideoConnector(image)}
    thinker = OmniThinker(ModernGPT(ModernConfig.from_config(cfg)), connectors,
                          {name: tok.special[f"<|{name}|>"] for name in connectors})
    return initialize(thinker, cfg, list(cfg.train.freeze), pretrained)


def omni_corpus(count=500, seed=0):
    """Text from every modality's data (and the chat template), for training one tokenizer."""
    import random

    from omni.data.multimodal.audio_text import synthetic
    from omni.data.multimodal.image_text import make_scene
    from omni.data.multimodal.video_text import make_clip
    from omni.eval.tasks.ifeval_mini import make_dialogue
    from omni.train.chat_template import render

    rng, lines = random.Random(seed), ["caption: transcribe:"]
    for i in range(count):
        scene, clip = make_scene(10**7 + i), make_clip(10**7 + i)
        lines += [scene["caption"]] + [f"{q['q']} {q['a']}" for q in scene["qa"] + clip["qa"]]
        lines += [synthetic("synthetic:commands", 10**7 + i)["text"], render(make_dialogue(rng))]
    return "\n".join(lines)

# %% [markdown]
# Assemble a small Thinker from the smoke config, with a tokenizer trained on the text of every
# modality: captions and questions, spoken commands, clip questions and chat conversations.

# %%
from omni.core.config import load_config
from omni.omni_model.assemble import assemble, omni_corpus
from omni.tokenizers.bpe import BPETokenizer

cfg = load_config("configs/smoke.toml", ["run.out_dir=../../runs"])
tok = BPETokenizer.train(omni_corpus(), cfg.model.vocab_size)
thinker = assemble(cfg, tok)
for name, c in thinker.connectors.items():
    print(f"{name:>5}: {sum(p.numel() for p in c.parameters()):,} connector parameters")
print(f"language model: {sum(p.numel() for p in thinker.lm.parameters()):,} parameters")

# %% [markdown]
# One batch can mix modalities too: each row has its own placeholders, and each connector fills
# its slots in order. Here is a batch of four rows, one per modality.

# %%
import copy

from omni.data.multimodal.audio_text import batch_features, synthetic
from omni.data.multimodal.collate import build_example, collate, to_images
from omni.data.multimodal.image_text import make_scene

scene = make_scene(1)
image = to_images([scene["image"]], cfg.vision.image_size)
counts = {"<|image|>": thinker.connectors["image"].n_tokens}
rows = [build_example(tok, "say hi", " hi", {}),
        build_example(tok, "<|image|>how many shapes are there?", " two", counts)]
mel = batch_features([synthetic("synthetic:commands", 1)["audio"]], cfg.audio.window_seconds)[0]
rows.append(build_example(tok, "<|audio|>transcribe:", " yes",
                          {"<|audio|>": thinker.connectors["audio"].n_tokens_for(mel)}))
video = torch.stack([image] * 2, dim=1)  # a two-frame clip
rows.append(build_example(tok, "<|video|>what shape?", " circle",
                          {"<|video|>": thinker.connectors["video"].n_tokens_for(video)}))
ids, labels, _ = collate(rows, tok.special["<|pad|>"])
logits, loss = thinker({"input_ids": ids, "image": image, "audio": mel, "video": video}, labels)
print(f"mixed batch: logits {tuple(logits.shape)}, loss {loss:.2f}")

# %% [markdown]
# ## 4. Shared or separate weights: a mixture of transformers
#
# Sharing every weight is cheap, but text, pixels and sound pull the same layers in different
# directions. A **mixture of transformers** gives each modality its own copy of some layers, here
# the feed-forward layers, and routes each token to its modality's copy by its placeholder kind.
# Attention stays shared, so tokens of all modalities still read each other. The copies start
# equal, so at the start the model computes exactly what the shared one does.

# %% tags=["export=omni/omni_model/thinker.py"]


def mixture_of_transformers(thinker):
    """Give every block one feed-forward copy per modality; they start equal."""
    for block in thinker.lm.blocks:
        block.ffn = ModalityFFN(block.ffn)
    return thinker

# %% [markdown]
# Check the promise on the mixed batch, and count the cost: four times the feed-forward weights,
# with the same compute per token.

# %%
from omni.omni_model.thinker import mixture_of_transformers

batch = {"input_ids": ids, "image": image, "audio": mel, "video": video}
mot = mixture_of_transformers(copy.deepcopy(thinker))
with torch.no_grad():
    same = torch.allclose(mot(batch)[0], thinker(batch)[0], atol=1e-5)
print(f"mixture of transformers equals the shared model at the start: {same}")
print(f"parameters: shared {sum(p.numel() for p in thinker.parameters()):,}, "
      f"mixture {sum(p.numel() for p in mot.parameters()):,}")

# %% [markdown]
# ## 5. A staged curriculum
#
# Training everything from the first step wastes the language model's skills: random connectors
# send it noise, and it learns to ignore its inputs. So omni models train in stages. Ours, used
# by the capstone's speedrun (Chapter 24), has five:
#
# | Stage | Trains | On | Taught in |
# |---|---|---|---|
# | S1 | the language model | text | Chapters 05–06 |
# | S2 | the connectors only, language model frozen | images and speech with captions and transcripts | Chapters 13–14 |
# | S3 | everything | every modality, balanced | this chapter |
# | S4 | everything | instructions and conversations in every modality | Chapter 21 |
# | S5 | the Talker only, Thinker frozen | spoken answers | Chapter 17 |
#
# Freezing is one switch per parameter: `requires_grad`. A frozen parameter gets no gradient, and
# the optimizer leaves it bit-for-bit unchanged. This becomes `omni/omni_model/stages.py`.

# %% tags=["export=omni/omni_model/stages.py"]
CURRICULUM = {
    "S1": {"trains": ["lm"], "data": ["text"]},
    "S2": {"trains": ["connectors"], "data": ["image", "audio"]},
    "S3": {"trains": ["all"], "data": ["text", "image", "audio", "video"]},
    "S4": {"trains": ["all"], "data": ["chat", "image", "audio", "video"]},
    "S5": {"trains": ["talker"], "data": ["spoken answers"]},
}


def set_trainable(model, trains):
    """Freeze everything, then unfreeze the parts named: 'lm', 'connectors' or 'all'."""
    model.requires_grad_("all" in trains)
    if "lm" in trains:
        model.lm.requires_grad_(True)
    if "connectors" in trains:
        model.connectors.requires_grad_(True)
    return model


def trainable_share(model):
    """Share of the parameters that will be trained."""
    params = list(model.parameters())
    return sum(p.numel() for p in params if p.requires_grad) / sum(p.numel() for p in params)

# %% [markdown]
# Stage S2 in action: one optimizer step, then check that the language model did not move.

# %%
from omni.omni_model.stages import set_trainable, trainable_share

model = set_trainable(copy.deepcopy(thinker), ["connectors"])
before = {k: v.clone() for k, v in model.lm.state_dict().items()}
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
model(batch, labels)[1].backward()
opt.step()
unchanged = all(torch.equal(before[k], v) for k, v in model.lm.state_dict().items())
print(f"S2 trains {trainable_share(model):.0%} of the weights; language model unchanged: "
      f"{unchanged}")

# %% [markdown]
# ## 6. Balancing the modalities
#
# Each modality has its own data and its own batcher from Chapters 11 and 13 to 15. A step uses one
# batch from one modality, and a *sampler* decides which, so that over many steps each modality
# gets its target share. Ours is deterministic: it always picks the modality furthest behind its
# target, so the shares are hit almost exactly, not just on average. The shares are a real knob:
# too little text and the model forgets how to write; too little of a new modality and it never
# learns it. This becomes `omni/omni_model/balance.py`.

# %% tags=["export=omni/omni_model/balance.py"]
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

# %% [markdown]
# `MixedBatches` asks the sampler which modality comes next and returns that batcher's batch.
# `TextBatches` wraps Chapter 11's chat data, so text batches look like the others.

# %% tags=["export=omni/omni_model/balance.py"]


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

# %% [markdown]
# Check the sampler against target shares of 40% text, 30% images, 20% speech and 10% video.

# %%
from omni.omni_model.balance import ModalitySampler

sampler = ModalitySampler({"text": 0.4, "image": 0.3, "audio": 0.2, "video": 0.1})
picks = [sampler.next() for _ in range(1000)]
print({name: f"{picks.count(name) / 10:.1f}%" for name in sampler.share})

# %% [markdown]
# ## 7. Joint training (stage S3)
#
# `train_omni` builds a batcher for each entry of `data.mixture`, with its weight, and trains the
# Thinker with Chapter 05's loop. Each entry names a dataset card (`data/cards/`), so every
# source has its license on record; `CARDS` says each card's modality and where its data comes from.
# The smoke run's cards are the synthetic sets of Chapters 11 and 13 to 15; the full run's are real
# datasets. `omni_scores` then asks each modality its own held-out questions.

# %% tags=["export=omni/omni_model/balance.py"]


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


# %% [markdown]
# `batcher` builds one modality's batcher, the same way its chapter did; `batchers_for` builds all
# of them from the mixture.

# %% tags=["export=omni/omni_model/balance.py"]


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

# %% [markdown]
# The scores reuse each chapter's own scorer: Chapter 11's instruction following, Chapter 13's
# visual question answering, Chapter 14's word error rate, Chapter 15's clip questions.

# %% tags=["export=omni/omni_model/balance.py"]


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

# %% [markdown]
# `train_omni` is stage S3 from a config: one tokenizer for every modality (or the one that
# `data.tokenizer` names), the assembled Thinker, the balanced batches, and Chapter 05's loop.

# %% tags=["export=omni/omni_model/balance.py"]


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

# %% [markdown]
# The stage `omni train omni-pretrain` wraps it.

# %% tags=["export=omni/train/stages/omni_pretrain.py"]
from omni.core.device import DEVICE
from omni.omni_model.balance import train_omni


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Stage S3: joint omni pretraining on the balanced mixture in data.mixture."""
    return train_omni(cfg, resume=resume, hooks=hooks, device=device)[3]

# %% [markdown]
# Train the smoke Thinker on all four modalities, then score each one. Before training, every
# score is near zero (and the word error rate near or above 1).

# %%
from omni.omni_model.balance import omni_scores, train_omni

if SMOKE:
    cfg.train.max_steps, cfg.eval.every_steps, cfg.run.name = 20, 20, "ch20-quick"
start = time.perf_counter()
thinker, tok, data, result = train_omni(cfg)
scores = omni_scores(thinker, tok, cfg, n=4 if SMOKE else 30)
print(f"trained in {time.perf_counter() - start:.0f} s; steps per modality: "
      f"{data.sampler.count}")
print({k: round(v, 2) for k, v in scores.items()})

# %% [markdown]
# Each modality learned while sharing one model, and the text skill from Chapter 11's data came
# along. The smoke model sees each modality only a few hundred times. So its scores are below those
# of the single-modality chapters; the full config trains far longer and starts from Chapter 15's
# model and reused encoders.

# %% [markdown]
# The function below trains from a config and reports every modality's score. It goes into
# `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Stage S3 from a config; print the steps per modality and the held-out scores."""
    import argparse

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.omni_model.balance import omni_scores, train_omni

    parser = argparse.ArgumentParser(description="Chapter 20: the omni Thinker")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    thinker, tok, data, _ = train_omni(cfg, resume=resolve_resume(args.resume, cfg))
    scores = omni_scores(thinker, tok, cfg, n=30)
    print(f"steps per modality {data.sampler.count}; "
          f"scores {({k: round(v, 2) for k, v in scores.items()})}")

# %% [markdown]
# Run it here with the smoke config and fewer steps.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs", "run.name=ch20-summary",
      f"train.max_steps={10 if SMOKE else 600}", "eval.every_steps=1000"])

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | The model ignores images or sound | Connectors were random when the language model started adapting | Align connectors first with the language model frozen (S2), then train jointly |
# | Text answers get worse during omni training | Too little text in the mixture | Keep 20% to 40% text; check a text score at every evaluation |
# | One modality never improves | Its share is too small, or its batches are much longer | Raise its weight; balance by tokens, not by batches |
# | Training breaks after unfreezing | The learning rate is right for connectors, too high for the language model | Lower the rate when unfreezing; or use a smaller rate for the language model |
# | Placeholder count mismatch errors | A connector's token count changed (image size, window) | Compute counts from the connector (`n_tokens_for`), never by hand |

# %% [markdown]
# ## Scale-up path
#
# - **The baseline Thinker:** `configs/full.toml` with reused encoders (SigLIP2, Whisper) and real
#   data for every modality; the capstone runs it as stage S3 of the speedrun.
# - **The pro tier:** a mixture-of-experts Thinker (Chapter 06), sharded with fully sharded data
#   parallel (FSDP) and expert parallelism (Chapter 10); the mixture-of-transformers option for
#   the feed-forward layers.
# - **Balance by tokens:** weight each modality by the tokens it adds, not the batches, once
#   sequence lengths differ a lot.

# %% [markdown]
# ## Recap
#
# - One Thinker reads every modality: connectors write into placeholder tokens of one sequence.
# - The design choices are input fusion, speech output, image output and shared weights.
# - A mixture of transformers gives each modality its own feed-forward weights, starting equal.
# - A staged curriculum freezes parts so new connectors cannot damage the language model.
# - A sampler keeps each modality at its target share of the training steps.

# %% [markdown]
# ## Exercises and quiz
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** count the tokens of each modality in a batch.
# 2. **Core:** change the mixture weights and measure what each modality gains or loses.
# 3. **Stretch:** train the mixture-of-transformers variant and compare.
#
# Then take the 10-question quiz in `quiz.md` on the design trade-offs; the answers are in
# `solutions/quiz_answers.md`.
#
# ## Further reading
#
# - [Omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures):
#   Qwen-Omni, MiniCPM-o, Baichuan-Omni and their training recipes.
# - [Unified understanding and generation](../../docs/resources.md#9-unified-understanding-and-generation-image-and-video-output):
#   early fusion, mixture of transformers and image output.
# - [Multimodal datasets](../../docs/resources.md#10-multimodal-datasets): data for each stage.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
