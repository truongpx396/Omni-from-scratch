# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 20 exercises
#
# Fill in each `TODO`. Then run this file. Each check prints "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: PyTorch and the mixture-of-transformers layer from the chapter.

# %%
import torch

from omni.omni_model.thinker import ModalityFFN

# %% [markdown]
# ## Exercise ch20.e1 (warm-up): tokens per modality
#
# Count the tokens of each kind in a batch of token ids: placeholder tokens by their modality, all
# other tokens as text, and padding not at all. `placeholders` maps a modality name to its token id.

# %%
def token_counts(input_ids, placeholders, pad_id):
    """{"text": n, then one entry per modality in placeholders}."""
    raise NotImplementedError("TODO: count each placeholder; the rest minus padding is text")

# %% [markdown]
# ## Exercise ch20.e2 (core): balance by tokens
#
# The chapter's sampler balances batches. But a video batch may hold ten times the tokens of a text
# batch. Given the average tokens per batch of each modality and the target share of tokens, return
# batch weights (summing to 1) that make each modality's share of tokens hit its target.

# %%
def batch_weights(tokens_per_batch, token_share):
    """{modality: batch weight}: weight proportional to target token share / tokens per batch."""
    raise NotImplementedError("TODO: divide, then normalize to sum to 1")

# %% [markdown]
# ## Exercise ch20.e3 (stretch): route by modality, by hand
#
# Write what `ModalityFFN` does without the class: given activations (B, T, d), modality ids (B, T)
# and one feed-forward module per modality, send each token through its modality's module.

# %%
def route_by_modality(x, modality, ffns):
    """Each token of x through ffns[its modality id]."""
    raise NotImplementedError("TODO: one masked call per modality")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def check_route(fn):
    """Matches ModalityFFN after its copies have drifted apart."""
    torch.manual_seed(0)
    layer = ModalityFFN(torch.nn.Linear(8, 8), n=3)
    for copy_ in layer.ffns:
        torch.nn.init.normal_(copy_.weight)
    x, modality = torch.randn(2, 5, 8), torch.randint(0, 3, (2, 5))
    layer.modality = modality
    return torch.allclose(fn(x, modality, layer.ffns), layer(x), atol=1e-6)


def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    ids = torch.tensor([[5, 9, 9, 6, 0], [7, 7, 7, 6, 6]])
    tests = {
        "e1": lambda: e1(ids, {"image": 9, "audio": 7}, 0) == {"text": 4, "image": 2, "audio": 3},
        "e2": lambda: all(abs(a - b) < 1e-9 for a, b in zip(
            e2({"text": 100, "video": 1000}, {"text": 0.5, "video": 0.5}).values(),
            [10 / 11, 1 / 11], strict=True)),
        "e3": lambda: check_route(e3),
    }
    results = {}
    for name, check in tests.items():
        try:
            results[name] = check()
        except NotImplementedError:
            results[name] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(token_counts, batch_weights, route_by_modality)
