# GENERATED from chapters/ch12_pref_rl/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch12_pref_rl (see its README for the explanation)."""

import torch
import torch.nn.functional as F

from omni.train.chat_template import encode_chat


def prompt_ids(tok, question):
    """A user question in the chat template, ending with an open assistant turn."""
    messages = [{"role": "user", "content": question}]
    return encode_chat(tok, messages, add_generation_prompt=True)[0]


def pick(logits, temperature, generator=None):
    """Next tokens (n, 1): greedy at temperature 0, else sampled from the softened distribution."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = F.softmax(logits.float() / temperature, dim=-1)
    if generator is not None and generator.device != probs.device:  # a seeded CPU generator
        picked = torch.multinomial(probs.to(generator.device), 1, generator=generator)
        return picked.to(probs.device)
    return torch.multinomial(probs, 1, generator=generator)


@torch.no_grad()
def sample_group(model, prompt, n, max_new_tokens, temperature, stop_id, pad_id, generator=None,
                 use_cache=True):
    """n answers to one prompt, sampled together: (n, T) tokens, padding after stop_id."""
    device = next(model.parameters()).device
    ids = torch.tensor([prompt] * n, device=device)
    cache = model.new_cache() if use_cache else None
    logits = model(ids, cache=cache)[0][:, -1]
    done, out = torch.zeros(n, dtype=torch.bool, device=device), []
    for _ in range(max_new_tokens):
        token = pick(logits, temperature, generator)
        token[done] = pad_id
        out.append(token)
        done |= token[:, 0] == stop_id
        if done.all():
            break
        if use_cache:
            logits = model(token, cache=cache)[0][:, -1]
        else:
            ids = torch.cat([ids, token], dim=1)
            logits = model(ids)[0][:, -1]
    return torch.cat(out, dim=1)


def answer_mask(tokens, stop_id):
    """1.0 for answer tokens up to and including the first stop_id, 0.0 after it."""
    stopped = (tokens == stop_id).long().cumsum(dim=1)
    return ((stopped == 0) | ((stopped == 1) & (tokens == stop_id))).float()


def answer_text(tok, tokens, stop_id):
    """The text of one answer row, without the stop token and padding."""
    row = tokens.tolist()
    return tok.decode(row[:row.index(stop_id)] if stop_id in row else row)


def token_logprobs(model, ids):
    """(B, T - 1) log-probabilities of ids[:, 1:], each given the tokens before it."""
    logits = model(ids)[0][:, :-1].float()
    return torch.log_softmax(logits, dim=-1).gather(-1, ids[:, 1:, None])[..., 0]


def pass_rate(model, tok, items, score, temperature=0.0, max_new_tokens=16, generator=None):
    """Mean score of one answer per item (greedy at temperature 0)."""
    stop, pad = tok.special["<|im_end|>"], tok.special["<|pad|>"]
    was_training = model.training
    model.eval()
    total = 0.0
    for item in items:
        tokens = sample_group(model, prompt_ids(tok, item["prompt"]), 1, max_new_tokens,
                              temperature, stop, pad, generator)
        total += score(answer_text(tok, tokens[0], stop), item)
    model.train(was_training)
    return total / len(items)
