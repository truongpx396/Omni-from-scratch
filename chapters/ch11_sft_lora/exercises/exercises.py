# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 11 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the chat template, the modern model and the LoRA tools from the chapter.

# %%
import torch
import torch.nn as nn

from omni.nn.modern.model import ModernConfig, ModernGPT, hidden_size
from omni.train.chat_template import render
from omni.train.lora import add_lora, count_trainable

# %% [markdown]
# ## Exercise ch11.e1 (warm-up): render a conversation
#
# Write the chat template yourself. Each message becomes `<|im_start|>`, the role, a new line, the
# content, `<|im_end|>` and a new line. Contents are plain strings here.

# %%
def render_by_hand(messages):
    """The chat template of messages, as one string."""
    raise NotImplementedError("TODO: one block per message, joined together")

# %% [markdown]
# ## Exercise ch11.e2 (core): count LoRA's parameters
#
# A LoRA adapter on a layer with `d_in` inputs and `d_out` outputs adds r × (d_in + d_out)
# parameters. Count the total for Chapter 06's model with grouped-query attention, for adapters on
# the attention layers only and on all linear layers. Keys and values have `n_kv_heads` heads of
# width d_model / n_heads; the feed-forward part has width `ffn` (gate, up and down).

# %%
def lora_parameter_count(d_model, n_layers, n_heads, n_kv_heads, ffn, r, targets):
    """Parameters that LoRA adds for targets 'attention' or 'all-linear'."""
    raise NotImplementedError("TODO: sum r * (d_in + d_out) over the wrapped layers")

# %% [markdown]
# ## Exercise ch11.e3 (stretch): DoRA
#
# DoRA (weight-decomposed low-rank adaptation) writes each row of a weight matrix as a length times
# a direction. It learns the lengths `m` directly and the direction with LoRA:
#
# W' = m × (W + scale × B A) / ‖W + scale × B A‖, with the norm taken over each row.
#
# Start `m` at the row lengths of W, so a fresh adapter changes nothing. Also write `merged_weight`.

# %%
class DoRALinear(nn.Module):
    """A frozen linear layer with a learned length per row and a LoRA-adapted direction."""

    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base, self.scale = base, alpha / r
        base.weight.requires_grad_(False)
        raise NotImplementedError("TODO: A (r, d_in) small random, B (d_out, r) zeros, m lengths")

    def merged_weight(self):
        """The weight W' that this layer applies."""
        raise NotImplementedError("TODO: direction = W + scale * B @ A, normalized per row")

    def forward(self, x):
        """x @ W'.T"""
        return x @ self.merged_weight().T

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def check_lora_count(count_fn):
    """Compare the formula with the real count on a small model, for both target sets."""
    c = ModernConfig(vocab_size=100, seq_len=16, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2)
    for targets in ("attention", "all-linear"):
        model = ModernGPT(c)
        add_lora(model, r=4, alpha=8, targets=targets)
        real = count_trainable(model)[0]
        if count_fn(64, 2, 4, 2, hidden_size(c), 4, targets) != real:
            return False
    return True


def check_dora(layer_cls):
    """A fresh DoRA layer changes nothing; its forward pass uses the merged weight."""
    torch.manual_seed(0)
    base = nn.Linear(16, 8, bias=False)
    layer, x = layer_cls(base, r=4, alpha=8), torch.randn(3, 16)
    fresh = torch.allclose(layer(x), base(x), atol=1e-5)
    with torch.no_grad():
        layer.B.normal_()
        layer.m.mul_(2)
    rows = layer.merged_weight().norm(dim=1)
    return fresh and torch.allclose(rows, layer.m, atol=1e-4) and layer.A.requires_grad

# %% [markdown]
# `run_checks` runs the three checks and reports each one.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    chat = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"}]
    results = {}
    for name, check in [("e1", lambda: e1(chat) == render(chat)),
                        ("e2", lambda: check_lora_count(e2)), ("e3", lambda: check_dora(e3))]:
        try:
            results[name] = check()
        except NotImplementedError:
            results[name] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(render_by_hand, lora_parameter_count, DoRALinear)
