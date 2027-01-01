# GENERATED from chapters/ch21_omni_posttrain/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch21_omni_posttrain (see its README for the explanation)."""

import random

import torch

from omni.core.device import DEVICE
from omni.train.chat_template import IGNORE, encode_chat


def encode_omni_chat(tok, messages, counts, add_generation_prompt=False):
    """(ids, labels) of a conversation; each placeholder grows to counts[placeholder] slots."""
    ids, labels = encode_chat(tok, messages, add_generation_prompt)
    out_ids, out_labels = [], []
    for i, label in zip(ids, labels, strict=True):
        name = next((p for p in counts if tok.special.get(p) == i), None)
        n = counts[name] if name else 1
        out_ids += [i] * n
        out_labels += [label] * n if name is None else [IGNORE] * n
    return out_ids, out_labels


def make_conversation(kind, rng):
    """(messages, raw media dict) of one conversation of a kind (see the table above)."""
    from omni.data.multimodal.audio_text import synthetic
    from omni.data.multimodal.image_text import make_scene
    from omni.data.multimodal.synth_speech import instruction_pair, speak
    from omni.data.multimodal.video_text import make_clip
    from omni.eval.tasks import ifeval_mini, safety_mini

    seed = rng.randrange(10**6)
    if kind == "image":
        scene = make_scene(seed)
        qa = rng.choice(scene["qa"])
        return _ask([{"type": "image"}, {"type": "text", "text": qa["q"]}], qa["a"]), {
            "image": scene["image"]}
    if kind == "spoken":
        question, answer = instruction_pair(random.Random(seed))
        return _ask([{"type": "audio"}], answer), {"audio": speak(question)}
    if kind == "transcribe":
        record = synthetic("synthetic:commands", seed)
        return _ask(TRANSCRIBE, record["text"]), {"audio": record["audio"]}
    if kind == "video":
        clip = make_clip(seed)
        qa = rng.choice(clip["qa"])
        content = [{"type": "video"}, {"type": "audio"}, {"type": "text", "text": qa["q"]}]
        return _ask(content, qa["a"]), {"video": clip, "audio": clip["audio"]}
    task = ifeval_mini if kind == "text" else safety_mini
    return task.make_dialogue(rng), {}


TRANSCRIBE = [{"type": "audio"}, {"type": "text", "text": "Write down what was said."}]
KIND_OF_CARD = {"shapes-synthetic": "image", "spoken-instruct-en": "spoken",
                "tone-speech-synthetic": "transcribe", "av-shapes-synthetic": "video",
                "ifeval-mini-dialogues": "text", "safety-mini": "safety"}  # card -> kind


def mixture_weights(mixture):
    """{kind: weight} from data.mixture entries, which name dataset cards."""
    return {KIND_OF_CARD[entry["card"]]: entry["weight"] for entry in mixture}


def _ask(content, answer):
    """A two-message conversation: the user's content, the assistant's answer."""
    return [{"role": "user", "content": content}, {"role": "assistant", "content": answer}]


def prepare_media(raw, thinker, cfg):
    """(tensors with a batch dimension of 1, placeholder counts) for one conversation's media."""
    from omni.data.multimodal.audio_text import batch_features
    from omni.data.multimodal.collate import to_images
    from omni.video.sampling import sample_frames

    c, tensors, counts = thinker.connectors, {}, {}
    if "image" in raw:
        tensors["image"] = to_images([raw["image"]], cfg.vision.image_size)
        counts["<|image|>"] = c["image"].n_tokens
    if "audio" in raw:
        tensors["audio"] = batch_features([raw["audio"]], cfg.audio.window_seconds)[0]
        counts["<|audio|>"] = c["audio"].n_tokens_for(tensors["audio"])
    if "video" in raw:
        clip = raw["video"]
        frames = sample_frames(clip["frames"], clip["fps"], cfg.video.fps, cfg.video.max_frames)[0]
        tensors["video"] = to_images(list(frames), cfg.vision.image_size)[None]
        counts["<|video|>"] = c["video"].n_tokens_for(tensors["video"])
    return tensors, counts


def collate_omni(conversations, tok, thinker, cfg, device=DEVICE):
    """[(messages, media)] -> (batch dict with stacked media per kind, labels)."""
    from omni.data.multimodal.collate import collate

    rows, media = [], {"image": [], "audio": [], "video": []}
    for messages, raw in conversations:
        tensors, counts = prepare_media(raw, thinker, cfg)
        for kind, t in tensors.items():
            media[kind].append(t)
        ids, labels = encode_omni_chat(tok, messages, counts)
        rows.append((ids[:-1], labels[1:]))  # each position predicts the next token
    ids, labels, _ = collate(rows, tok.special["<|pad|>"])
    batch = {"input_ids": ids, **{k: torch.cat(v) for k, v in media.items() if v}}
    return {k: v.to(device) for k, v in batch.items()}, labels.to(device)


class OmniChatBatches:
    """Mixed-kind conversation batches for Chapter 05's loop."""

    def __init__(self, tok, thinker, cfg, weights, seed=0):
        self.tok, self.thinker, self.cfg, self.weights = tok, thinker, cfg, weights
        self.rngs = {"train": random.Random(seed), "val": random.Random(seed + 10**6)}

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """batch_size conversations, each of a kind drawn with the weights."""
        rng = self.rngs[split]
        kinds = rng.choices(list(self.weights), list(self.weights.values()), k=batch_size)
        conversations = [make_conversation(kind, rng) for kind in kinds]
        return collate_omni(conversations, self.tok, self.thinker, self.cfg, device)


@torch.no_grad()
def omni_reply(thinker, tok, cfg, messages, raw=None, max_new_tokens=16):
    """The Thinker's greedy reply to a conversation (the last turn is the user's)."""
    device = next(thinker.parameters()).device
    tensors, counts = prepare_media(raw or {}, thinker, cfg)
    ids = encode_omni_chat(tok, messages, counts, add_generation_prompt=True)[0]
    batch = {"input_ids": torch.tensor([ids], device=device),
             **{k: v.to(device) for k, v in tensors.items()}}
    cache, out, stop = thinker.lm.new_cache(), [], tok.special["<|im_end|>"]
    logits = thinker(batch, cache=cache)[0]
    for _ in range(max_new_tokens):
        token = int(logits[0, -1].argmax())
        if token == stop:
            break
        out.append(token)
        logits = thinker.lm(torch.tensor([[token]], device=device), cache=cache)[0]
    return tok.decode(out).strip()


def normalize(text):
    """Lower case, no punctuation, single spaces."""
    import re
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def omni_chat_scores(thinker, tok, cfg, n=20):
    """{image, spoken, video, text, safety} on held-out conversations (seeds from 10**7)."""
    from omni.data.multimodal.image_text import make_scene
    from omni.data.multimodal.synth_speech import instruction_pair, speak
    from omni.data.multimodal.video_text import make_clip
    from omni.eval.tasks import ifeval_mini, safety_mini

    thinker.eval()
    ask = lambda content, raw: omni_reply(thinker, tok, cfg, [  # noqa: E731
        {"role": "user", "content": content}], raw)
    right = {"image": 0, "spoken": 0, "video": 0}
    for i in range(10**7, 10**7 + n):
        scene = make_scene(i)
        qa = scene["qa"][0]
        right["image"] += normalize(ask([{"type": "image"}, {"type": "text", "text": qa["q"]}],
                                        {"image": scene["image"]})) == normalize(qa["a"])
        question, answer = instruction_pair(random.Random(i))
        right["spoken"] += normalize(ask([{"type": "audio"}], {"audio": speak(question)})) == answer
        clip = make_clip(i)
        qa = clip["qa"][0]
        content = [{"type": "video"}, {"type": "audio"}, {"type": "text", "text": qa["q"]}]
        reply = ask(content, {"video": clip, "audio": clip["audio"]})
        right["video"] += normalize(reply) == normalize(qa["a"])
    scores = {k: v / n for k, v in right.items()}
    for name, task in (("text", ifeval_mini), ("safety", safety_mini)):
        items = task.eval_items(n)
        scores[name] = sum(task.score(ask(item["prompt"], {}), item) for item in items) / len(items)
    thinker.train()
    return scores


def text_regression(before, after, tolerance=0.05):
    """{"drop", "ok"}: ok is False when the text score fell by more than the tolerance."""
    drop = before - after
    return {"drop": drop, "ok": drop <= tolerance}


def vqa_reward(response, gold):
    """1.0 if the normalized answer matches the gold one."""
    return float(normalize(response) == normalize(gold))


@torch.no_grad()
def sample_reply(thinker, tok, cfg, messages, raw, temperature=1.0, generator=None,
                 max_new_tokens=8):
    """One sampled reply (temperature > 0), for best-of-n and reinforcement learning."""
    device = next(thinker.parameters()).device
    tensors, counts = prepare_media(raw, thinker, cfg)
    ids = encode_omni_chat(tok, messages, counts, add_generation_prompt=True)[0]
    batch = {"input_ids": torch.tensor([ids], device=device),
             **{k: v.to(device) for k, v in tensors.items()}}
    cache, out, stop = thinker.lm.new_cache(), [], tok.special["<|im_end|>"]
    logits = thinker(batch, cache=cache)[0]
    for _ in range(max_new_tokens):
        probs = torch.softmax(logits[0, -1].float() / temperature, dim=-1)
        if generator is not None and generator.device != probs.device:  # a seeded CPU generator
            probs = probs.to(generator.device)
        token = int(torch.multinomial(probs, 1, generator=generator))
        if token == stop:
            break
        out.append(token)
        logits = thinker.lm(torch.tensor([[token]], device=device), cache=cache)[0]
    return tok.decode(out).strip()


def train_omni_sft(cfg, resume=None, hooks=None, device=DEVICE):
    """Stage S4 from a config; returns (Thinker, tokenizer, summary)."""
    from omni.core.checkpoint import load_checkpoint
    from omni.core.config import load_config
    from omni.core.logging import make_run_dir
    from omni.core.seed import seed_everything
    from omni.omni_model.assemble import assemble
    from omni.tokenizers.bpe import BPETokenizer
    from omni.train.loop import train
    from omni.train.sft import base_folder

    seed_everything(cfg.run.seed)
    folder = base_folder(cfg)
    base = load_config(folder / "config.resolved.toml")
    cfg.model, cfg.vision, cfg.audio, cfg.video = base.model, base.vision, base.audio, base.video
    tok = BPETokenizer.load(folder / "tokenizer.json")
    thinker = assemble(cfg, tok, pretrained=False)
    load_checkpoint(folder, thinker, restore_rng=False)
    weights = mixture_weights(cfg.data.mixture)
    run_dir = make_run_dir(cfg)
    summary = train(thinker, OmniChatBatches(tok, thinker, cfg, weights, cfg.run.seed), cfg, hooks,
                    run_dir, resume, device)
    tok.save(run_dir / "checkpoints" / "last" / "tokenizer.json")
    return thinker, tok, summary
