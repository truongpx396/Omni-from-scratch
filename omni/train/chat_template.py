# GENERATED from chapters/ch11_sft_lora/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch11_sft_lora (see its README for the explanation)."""

import re

MEDIA = ("image", "audio", "video")
IGNORE = -100  # label value that cross-entropy skips


def content_text(content):
    """A message's content as text; media parts become placeholders such as <|image|>."""
    if isinstance(content, str):
        return content
    return "".join(p["text"] if p["type"] == "text" else f"<|{p['type']}|>" for p in content)


def render(messages, add_generation_prompt=False):
    """Messages -> one string; with add_generation_prompt, end with an open assistant turn."""
    text = "".join(f"<|im_start|>{m['role']}\n{content_text(m['content'])}<|im_end|>\n"
                   for m in messages)
    return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def split_content(text):
    """Text with placeholders -> plain text, or a list of text and media parts."""
    pieces = re.split(r"<\|(" + "|".join(MEDIA) + r")\|>", text)
    if len(pieces) == 1:
        return text
    parts = []
    for i, piece in enumerate(pieces):
        if i % 2:
            parts.append({"type": piece})
        elif piece:
            parts.append({"type": "text", "text": piece})
    return parts


def parse(text):
    """The inverse of render: a rendered string -> the list of messages."""
    turns = re.findall(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>\n", text, flags=re.S)
    return [{"role": role, "content": split_content(body)} for role, body in turns]


def encode_chat(tok, messages, add_generation_prompt=False):
    """(token ids, labels): labels copy each assistant reply and its <|im_end|>, else IGNORE."""
    ids, labels = [], []
    for m in messages:
        head = tok.encode(f"<|im_start|>{m['role']}\n")
        body = tok.encode(content_text(m["content"]) + "<|im_end|>")
        tail = tok.encode("\n")
        learn = body if m["role"] == "assistant" else [IGNORE] * len(body)
        ids += head + body + tail
        labels += [IGNORE] * len(head) + learn + [IGNORE] * len(tail)
    if add_generation_prompt:
        head = tok.encode("<|im_start|>assistant\n")
        ids, labels = ids + head, labels + [IGNORE] * len(head)
    return ids, labels
