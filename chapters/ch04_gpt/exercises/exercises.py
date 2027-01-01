# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 04 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the model pieces from the chapter.

# %%
import torch

from omni.nn.gpt import GPT, GPTConfig, param_count

# %% [markdown]
# ## Exercise ch04.e1 (warm-up): parameters per block
#
# Return how many parameters one extra block adds to a model with width d. Use the formula from
# section 5, then check it by building models with 2 and 3 blocks.

# %%
def params_per_block(d_model):
    """Parameters added by one transformer block of width d_model."""
    raise NotImplementedError("TODO: attention + feed-forward + two norms")

# %% [markdown]
# ## Exercise ch04.e2 (core): a repetition penalty
#
# Generated text often repeats itself. A **repetition penalty** makes tokens that already appeared
# less likely. For each seen token: divide its logit by the penalty if positive, multiply it if
# negative. Return new logits; do not change the input.

# %%
def apply_repetition_penalty(logits, seen_ids, penalty=1.3):
    """logits: (vocab,) tensor; seen_ids: list of ids already generated."""
    raise NotImplementedError("TODO: penalize every id in seen_ids once")

# %% [markdown]
# ## Exercise ch04.e3 (stretch): training memory for one billion parameters
#
# Training with the AdamW optimizer in 32-bit numbers stores, per parameter: the weight, its
# gradient, and two optimizer averages. Each takes 4 bytes. Return the total in gigabytes (1e9
# bytes) for n parameters, ignoring activations.

# %%
def training_memory_gb(n_params):
    """Weights + gradients + two AdamW moments, 4 bytes each, in GB."""
    raise NotImplementedError("TODO: count bytes per parameter")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        def size(layers):
            """Counted parameters of a small GPT with this many blocks."""
            c = GPTConfig(vocab_size=100, seq_len=16, d_model=48, n_layers=layers, n_heads=4)
            return sum(p.numel() for p in GPT(c).parameters())
        results["e1"] = e1(48) == size(3) - size(2) and e1(768) == 7_087_872
    except NotImplementedError:
        results["e1"] = None
    try:
        logits = torch.tensor([2.6, -1.3, 0.5, 4.0])
        before = logits.clone()
        out = e2(logits, [0, 1, 1])
        expected = torch.tensor([2.0, -1.69, 0.5, 4.0])
        results["e2"] = torch.allclose(out, expected) and torch.equal(logits, before)
    except NotImplementedError:
        results["e2"] = None
    try:
        results["e3"] = abs(e3(1e9) - 16.0) < 1e-9 and param_count(GPTConfig()) > 0
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(params_per_block, apply_repetition_penalty, training_memory_gb)
