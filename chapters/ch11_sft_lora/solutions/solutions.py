# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 11 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

# %% [markdown]
# ## ch11.e1: the chat template by hand
#
# The template is plain string formatting. What matters is that training and chat use exactly the
# same one, down to each new line.

# %%
def render_by_hand(messages):
    """The chat template of messages, as one string."""
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)

# %% [markdown]
# ## ch11.e2: LoRA's parameter count
#
# With grouped-query attention, keys and values are narrower than queries, so their adapters are
# smaller. Adding the feed-forward layers more than doubles the count, because they are the widest
# layers in the model.

# %%
def lora_parameter_count(d_model, n_layers, n_heads, n_kv_heads, ffn, r, targets):
    """Parameters that LoRA adds for targets 'attention' or 'all-linear'."""
    kv = n_kv_heads * (d_model // n_heads)
    shapes = [(d_model, d_model), (d_model, kv), (d_model, kv), (d_model, d_model)]
    if targets == "all-linear":
        shapes += [(d_model, ffn), (d_model, ffn), (ffn, d_model)]
    return n_layers * sum(r * (d_in + d_out) for d_in, d_out in shapes)

# %% [markdown]
# ## ch11.e3: DoRA
#
# The length of each row starts at the base weight's row length, and B starts at zero, so the
# fresh layer is the base layer. During training, the lengths and directions move separately,
# which the DoRA paper found closer to how full fine-tuning changes weights.

# %%
class DoRALinear(nn.Module):
    """A frozen linear layer with a learned length per row and a LoRA-adapted direction."""

    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base, self.scale = base, alpha / r
        base.weight.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) / base.in_features ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.m = nn.Parameter(base.weight.detach().norm(dim=1).clone())

    def merged_weight(self):
        """The weight W' that this layer applies."""
        direction = self.base.weight + self.scale * self.B @ self.A
        return self.m[:, None] * direction / direction.norm(dim=1, keepdim=True)

    def forward(self, x):
        """x @ W'.T"""
        return x @ self.merged_weight().T

# %% [markdown]
# Run the checks on the three answers.

# %%
run_checks(render_by_hand, lora_parameter_count, DoRALinear)
