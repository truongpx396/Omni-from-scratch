# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 03: Attention from scratch
#
# **In one sentence:** attention lets every word in a sentence look at the other words and
# pull in the information it needs.
#
# **Everyday analogy:** think of a library. You walk in with a question, and every book has a
# label on its spine. You read mostly from the books whose labels match your question best.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Words as vectors] --> B[Queries, keys, values]
#     B --> C[Match scores]
#     C --> D[Softmax weights]
#     D --> E[Weighted mix of values]
#     E --> F[Context-aware vectors]
#     classDef raw fill:#d9f2d9,stroke:#2e7d32
#     classDef step fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A raw
#     class B,C,D step
#     class E model
#     class F out
# ```
#
# By the end, you will have a **multi-head attention** layer. It is the heart of every modern
# language model. You will also prove that it matches PyTorch's own version.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | compute attention by hand; build one head; add a causal mask; build many heads; check against PyTorch |
# | **You need** | Chapter 01 (tensors). Chapter 02 is helpful but not required. |
# | **Reading time** | about 45 minutes |
# | **Compute** | under 1 minute on a laptop CPU. No GPU needed. |
# | **Tracks** | required for Laptop, Single-GPU and Scale-up; optional for Practitioner |

# %% [markdown]
# ## Setup
#
# We only need PyTorch. These imports also go into the shared library file.

# %% tags=["summary", "export=omni/nn/attention.py"]
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# %% [markdown]
# The seed makes your random numbers match the expected outputs. Short printouts keep them easy
# to read.

# %%
torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)

# %% [markdown]
# ## 1. Why words need context
#
# Read these two sentences:
#
# - "I sat on the river *bank*."
# - "I put money in the *bank*."
#
# The word "bank" is the same. Its meaning is not. You only know the meaning by looking at the
# other words. A model has the same problem. Each word starts as a fixed list of numbers. We
# need a way for each word to borrow information from its neighbors.
#
# That way is **attention**. Each word asks a question. Every word offers an answer. Each word
# then takes a weighted mix of the answers.

# %% [markdown]
# ## 2. A tiny example you can check by hand
#
# We use three words. Each word is a vector with two numbers:
#
# | word | vector |
# |---|---|
# | the | [1, 0] |
# | cat | [0, 1] |
# | sat | [1, 1] |
#
# Attention has three steps:
#
# 1. **Score.** Compare every pair of words with a dot product. A bigger score means a better
#    match.
# 2. **Normalize.** Turn each row of scores into weights that add up to 1. This step is called
#    **softmax**.
# 3. **Mix.** Each word's output is the weighted average of all word vectors.
#
# Let us do row 1 ("the") on paper. Its scores against the three words are 1, 0 and 1. Softmax
# divides e to the power of each score by their total: e, 1 and e, divided by 2e + 1. With
# e ≈ 2.718, the weights are 0.4223, 0.1554 and 0.4223. The output is
# 0.4223·[1, 0] + 0.1554·[0, 1] + 0.4223·[1, 1] = [0.8446, 0.5777].
#
# Now let the computer do all three rows.

# %%
x = torch.tensor([[1.0, 0.0],   # "the"
                  [0.0, 1.0],   # "cat"
                  [1.0, 1.0]])  # "sat"

scores = x @ x.T                          # step 1: every pair, by dot product
weights = torch.softmax(scores, dim=-1)   # step 2: each row now sums to 1
tiny_output = weights @ x                 # step 3: weighted mix of the vectors

print("scores:\n", scores)
print("weights:\n", weights)
print("output:\n", tiny_output)

# %% [markdown]
# **Expected output**
#
# ```text
# scores:
#  tensor([[1., 0., 1.],
#         [0., 1., 1.],
#         [1., 1., 2.]])
# weights:
#  tensor([[0.4223, 0.1554, 0.4223],
#         [0.1554, 0.4223, 0.4223],
#         [0.2119, 0.2119, 0.5761]])
# output:
#  tensor([[0.8446, 0.5777],
#         [0.5777, 0.8446],
#         [0.7881, 0.7881]])
# ```
#
# Row 1 matches your paper result. Notice that "sat" pays most attention to itself (0.5761).
# Its vector [1, 1] overlaps with both other words, and fully with itself.

# %% [markdown]
# ## 3. Queries, keys and values
#
# In the tiny example, each word used the same vector for three different jobs. Real attention
# gives each job its own vector, made by a small learned layer:
#
# - The **query** is the question a word asks ("what do I need?").
# - The **key** is the label a word shows ("what do I contain?").
# - The **value** is the content a word hands over if it is chosen.
#
# Back to the library: the query is your question, the key is the spine label, and the value
# is the text inside the book. The model learns these three layers during training.
#
# One more detail matters. We divide the scores by the square root of the vector size. The next
# section shows why. For now, here is one complete **attention head**.

# %%
class SingleHeadAttention(nn.Module):
    """One attention head: make queries, keys and values, then mix the values."""

    def __init__(self, d_model, d_head):
        super().__init__()
        self.q = nn.Linear(d_model, d_head)  # question
        self.k = nn.Linear(d_model, d_head)  # label
        self.v = nn.Linear(d_model, d_head)  # content

    def forward(self, x, mask=None):
        """Map x of shape (batch, tokens, d_model) to (batch, tokens, d_head)."""
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        return torch.softmax(scores, dim=-1) @ v


head = SingleHeadAttention(d_model=8, d_head=4)
print(head(torch.randn(1, 5, 8)).shape)  # 1 sentence, 5 words, 4 numbers per word

# %% [markdown]
# **Expected output**
#
# ```text
# torch.Size([1, 5, 4])
# ```

# %% [markdown]
# ## 4. Why we divide by √d
#
# A dot product adds up one product per number in the vector. Longer vectors give bigger
# sums. Their spread grows with the square root of the length, written √d.
#
# Big scores are a problem. Softmax turns them into weights like 0.99 and 0.01. Then each word
# looks at only one other word, and learning gets slow. Dividing by √d keeps the spread
# near 1 at any size. Let us measure it.

# %%
for d in [4, 64, 1024]:
    q, k = torch.randn(1000, d), torch.randn(1000, d)
    raw = (q * k).sum(dim=-1)  # 1000 random dot products
    print(f"d={d:5d}   spread before: {raw.std():6.2f}   after dividing by sqrt(d): "
          f"{(raw / math.sqrt(d)).std():.2f}")

# %% [markdown]
# **Expected output** (your last digits may differ slightly)
#
# ```text
# d=    4   spread before:   1.96   after dividing by sqrt(d): 0.98
# d=   64   spread before:   8.46   after dividing by sqrt(d): 1.06
# d= 1024   spread before:  31.69   after dividing by sqrt(d): 0.99
# ```
#
# Before scaling, the spread is roughly √d: 2, 8 and 32. After scaling, it stays near 1.

# %% [markdown]
# ## 5. No peeking: the causal mask
#
# A language model predicts the next word. While it learns, it sees whole sentences. So we must
# stop each word from looking at the words after it. Otherwise it could copy the answer.
#
# A **causal mask** is a grid of yes/no values. Word i may look at word j only if j comes at or
# before i. The grid is a lower triangle. We set every "no" score to minus infinity. Softmax
# turns minus infinity into a weight of exactly 0.

# %% tags=["summary", "export=omni/nn/attention.py"]
def causal_mask(n_tokens, device=None):
    """Return a bool grid where True means 'token i may look at token j' (j <= i)."""
    return torch.ones(n_tokens, n_tokens, dtype=torch.bool, device=device).tril()

# %% [markdown]
# Print the grid for four words. A 1 means "may look".

# %%
print(causal_mask(4).int())

# %% [markdown]
# **Expected output**
#
# ```text
# tensor([[1, 0, 0, 0],
#         [1, 1, 0, 0],
#         [1, 1, 1, 0],
#         [1, 1, 1, 1]], dtype=torch.int32)
# ```
#
# Now prove the mask works. We change only the last word, by a lot. If the mask works, the
# outputs for the first four words must not move at all.

# %%
head = SingleHeadAttention(d_model=8, d_head=8)
x = torch.randn(1, 5, 8)
before = head(x, mask=causal_mask(5))

x_changed = x.clone()
x_changed[0, -1] += 100.0  # change only the LAST word
after = head(x_changed, mask=causal_mask(5))

print("first 4 outputs unchanged:", torch.allclose(before[0, :4], after[0, :4]))
print("last output changed:      ", not torch.allclose(before[0, 4], after[0, 4]))

# %% [markdown]
# **Expected output**
#
# ```text
# first 4 outputs unchanged: True
# last output changed:       True
# ```

# %% [markdown]
# ## 6. Many heads: looking for several things at once
#
# One head can only learn one way of matching words. A word may need several things at once:
# its subject, its verb, and the previous word. So we run several smaller heads side by side.
# Then we glue their outputs together and mix them with one more layer. This is called
# **multi-head attention (MHA)**.
#
# First, the easy-to-read version. It loops over a list of heads.

# %%
class LoopedMultiHead(nn.Module):
    """Several single heads side by side. Easy to read, but slow to run."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must split evenly into heads"
        d_head = d_model // n_heads
        self.heads = nn.ModuleList(SingleHeadAttention(d_model, d_head) for _ in range(n_heads))
        self.out = nn.Linear(d_model, d_model)  # mixes the heads together

    def forward(self, x, mask=None):
        """Run every head, glue the results side by side, then mix them."""
        return self.out(torch.cat([h(x, mask) for h in self.heads], dim=-1))


looped = LoopedMultiHead(d_model=8, n_heads=2)
print(looped(torch.randn(1, 5, 8), mask=causal_mask(5)).shape)

# %% [markdown]
# **Expected output**
#
# ```text
# torch.Size([1, 5, 8])
# ```
#
# The loop runs one head at a time. A GPU is fastest when it does one big job instead of many
# small ones. So the real version computes all heads in a single matrix multiply.
#
# The trick is reshaping. We make queries, keys and values for all heads at once. Then we cut
# each vector into equal slices, one slice per head. The shape changes from
# (batch, tokens, d_model) to (batch, heads, tokens, d_head). The attention math stays the same.
#
# This cell becomes part of the shared library, in `omni/nn/attention.py`. Later chapters
# import it from there.

# %% tags=["summary", "export=omni/nn/attention.py"]
def attention(q, k, v, mask=None, dropout_p=0.0):
    """Scaled dot-product attention on tensors shaped (..., tokens, d_head)."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.dropout(torch.softmax(scores, dim=-1), p=dropout_p)
    return weights @ v


class MultiHeadAttention(nn.Module):
    """Batched multi-head attention: all heads in one matrix multiply."""

    def __init__(self, d_model, n_heads, dropout=0.0, causal=True, fused=False):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must split evenly into heads"
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)  # queries, keys, values for all heads
        self.out = nn.Linear(d_model, d_model)
        self.dropout, self.causal, self.fused = dropout, causal, fused

    def forward(self, x):
        """Map x of shape (batch, tokens, d_model) to the same shape."""
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        # (B, T, C) -> (B, heads, T, d_head): each head gets its own slice
        q, k, v = (t.view(B, T, self.n_heads, self.d_head).transpose(1, 2) for t in (q, k, v))
        p = self.dropout if self.training else 0.0
        if self.fused:  # PyTorch's optimized kernel, same math
            y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal, dropout_p=p)
        else:
            mask = causal_mask(T, x.device) if self.causal else None
            y = attention(q, k, v, mask, dropout_p=p)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # glue the heads back together
        return self.out(y)


# %% [markdown]
# Is the fast version really the same math? Copy the looped version's weights into the batched
# version. Then both must give the same answer.

# %%
@torch.no_grad()
def copy_looped_into_batched(looped, batched):
    """Copy weights so both versions compute exactly the same function."""
    C = batched.out.in_features
    for i, name in enumerate(["q", "k", "v"]):
        rows = slice(i * C, (i + 1) * C)  # the q, k or v block of the big qkv layer
        batched.qkv.weight[rows] = torch.cat([getattr(h, name).weight for h in looped.heads])
        batched.qkv.bias[rows] = torch.cat([getattr(h, name).bias for h in looped.heads])
    batched.out.load_state_dict(looped.out.state_dict())


looped = LoopedMultiHead(d_model=32, n_heads=4)
batched = MultiHeadAttention(d_model=32, n_heads=4)
copy_looped_into_batched(looped, batched)

x = torch.randn(2, 10, 32)
diff = (looped(x, mask=causal_mask(10)) - batched(x)).abs().max().item()
print(f"largest difference, looped vs batched: {diff:.1e}")

# %% [markdown]
# **Expected output** (any value below 1e-5 is a pass)
#
# ```text
# largest difference, looped vs batched: 1.8e-07
# ```
#
# The difference is tiny rounding noise. Same math, different speed.

# %% [markdown]
# ## 7. Test against a reference
#
# Never trust your own code just because it runs. Compare it with a trusted version. PyTorch
# ships its own multi-head attention layer, `nn.MultiheadAttention`. It stores its weights in
# the same order as ours, so we can copy them across.
#
# One detail: PyTorch's mask uses the opposite meaning. True means "blocked". So we pass the
# flipped mask, `~causal_mask(T)`.

# %%
torch.manual_seed(0)
ours = MultiHeadAttention(d_model=32, n_heads=4)
ref = nn.MultiheadAttention(embed_dim=32, num_heads=4, batch_first=True)
with torch.no_grad():
    ref.in_proj_weight.copy_(ours.qkv.weight)
    ref.in_proj_bias.copy_(ours.qkv.bias)
    ref.out_proj.load_state_dict(ours.out.state_dict())

x = torch.randn(2, 10, 32)
expected, _ = ref(x, x, x, attn_mask=~causal_mask(10), need_weights=False)
print(f"max difference vs PyTorch: {(ours(x) - expected).abs().max().item():.1e}")

# %% [markdown]
# **Expected output** (any value below 1e-5 is a pass)
#
# ```text
# max difference vs PyTorch: 1.2e-07
# ```
#
# The chapter tests in `tests/test_reference.py` run this check and several more. Run them
# with `uv run pytest chapters/ch03_attention/tests`.

# %% [markdown]
# ## 8. The efficient version, measured
#
# Our code builds the full grid of scores, one number per pair of words. PyTorch also has a
# **fused kernel**, `F.scaled_dot_product_attention`. It does the same math in fewer passes
# over memory. On a GPU it can use **FlashAttention**, which never stores the full grid at once.
#
# Set `fused=True` and compare speed. We copy the weights so both layers compute the same thing.

# %%
import time


def time_ms(layer, x, repeats=20):
    """Average time of one forward pass, in milliseconds."""
    with torch.no_grad():
        layer(x)  # warm-up run
        start = time.perf_counter()
        for _ in range(repeats):
            layer(x)
    return (time.perf_counter() - start) / repeats * 1000


naive = MultiHeadAttention(d_model=256, n_heads=8).eval()
fused = MultiHeadAttention(d_model=256, n_heads=8, fused=True).eval()
fused.load_state_dict(naive.state_dict())

x = torch.randn(4, 256, 256)  # 4 sentences, 256 words, 256 numbers per word
print(f"same answer: {torch.allclose(naive(x), fused(x), atol=1e-5)}")
t_naive, t_fused = time_ms(naive, x), time_ms(fused, x)
print(f"naive: {t_naive:.1f} ms   fused: {t_fused:.1f} ms   speed-up: {t_naive / t_fused:.1f}x")

# %% [markdown]
# **Expected output** (measured on an Apple Silicon laptop CPU; your timings will differ)
#
# ```text
# same answer: True
# naive: 2.8 ms   fused: 1.3 ms   speed-up: 2.1x
# ```
#
# On a laptop CPU the fused version is usually 1.5–4× faster. On a GPU the gap is much larger,
# and memory use drops too. Chapter 08 measures this in detail.
#
# Why does memory matter? The score grid grows with the *square* of the sentence length. Let
# us compute its size for one layer with 16 heads. We store each number in 2 bytes.

# %%
for n_tokens in [1_024, 8_192, 32_768, 131_072]:
    grid_bytes = n_tokens * n_tokens * 16 * 2
    print(f"{n_tokens:>7,} tokens -> score grid of {grid_bytes / 1e9:8.2f} GB")

# %% [markdown]
# **Expected output**
#
# ```text
#   1,024 tokens -> score grid of     0.03 GB
#   8,192 tokens -> score grid of     2.15 GB
#  32,768 tokens -> score grid of    34.36 GB
# 131,072 tokens -> score grid of   549.76 GB
# ```
#
# Doubling the length makes the grid four times bigger. This is why long inputs need fused
# kernels that never store the whole grid.

# %% [markdown]
# ## 9. The whole chapter in one command
#
# Everything above can run as one script. The function below reads its sizes from a config
# file, then repeats the two most important checks. It goes into `summary.py`, so you can run
# `python summary.py --config configs/smoke.toml` from a terminal.

# %% tags=["summary"]
def main(argv=None):
    """Check attention against PyTorch and the causal mask, at the sizes in a config file."""
    import argparse

    from omni.core.config import load_config
    from omni.core.seed import seed_everything

    parser = argparse.ArgumentParser(description="Chapter 03: attention from scratch")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.run.seed)
    d_model, n_heads = cfg.model.d_model, cfg.model.n_heads

    ours = MultiHeadAttention(d_model, n_heads).eval()
    ref = nn.MultiheadAttention(d_model, n_heads, batch_first=True).eval()
    with torch.no_grad():
        ref.in_proj_weight.copy_(ours.qkv.weight)
        ref.in_proj_bias.copy_(ours.qkv.bias)
        ref.out_proj.load_state_dict(ours.out.state_dict())
        x = torch.randn(2, 10, d_model)
        expected, _ = ref(x, x, x, attn_mask=~causal_mask(10), need_weights=False)
        print(f"max difference vs PyTorch: {(ours(x) - expected).abs().max().item():.1e}")
        changed = x.clone()
        changed[:, -1] += 100.0  # change only the last word
        same = torch.allclose(ours(x)[:, :9], ours(changed)[:, :9], atol=1e-6)
    print(f"first 9 outputs unchanged: {same}")

# %% [markdown]
# Run it here with the smoke config. In a terminal, `summary.py` does the same thing.

# %%
main(["--config", "configs/smoke.toml"])

# %% [markdown]
# **Expected output** (any difference below 1e-5 is a pass)
#
# ```text
# max difference vs PyTorch: 1.2e-07
# first 9 outputs unchanged: True
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | Loss is fine at first, then training is very slow | Forgot to divide scores by √d | Divide by `math.sqrt(d_head)` |
# | Training loss is suspiciously low, generation is nonsense | Causal mask missing or flipped | Run the "change the last word" check from section 5 |
# | Output is `nan` | A row where every score is masked, often from padding | Make sure every token can see at least itself |
# | Shapes look right, results are wrong | Softmax over the wrong dimension | Use `dim=-1`, so each row sums to 1 |
# | `view` raises an error after `transpose` | Tensor is no longer contiguous in memory | Call `.contiguous()` before `.view` |
# | Your mask works, PyTorch's does not | True/False meanings are opposite | PyTorch's `nn.MultiheadAttention` blocks where the mask is True |

# %% [markdown]
# ## Scale-up path
#
# - **At 10× longer inputs:** the score grid is 100× bigger. Use the fused kernel (Chapter 08).
# - **At 100× more users:** generating text repeats the same keys and values. Store them in a
#   **key-value (KV) cache** (Chapter 06).
# - **At 100× bigger models:** heads can share keys and values to save memory. This is
#   **grouped-query attention (GQA)** (Chapter 06).
# - **At very long inputs:** split the sentence across several GPUs. This is **context
#   parallelism** (Chapter 10).

# %% [markdown]
# ## Recap
#
# - Attention lets each word build its meaning from the words around it.
# - Each word makes a query, a key and a value, and matches queries against keys.
# - Dividing scores by √d keeps softmax from becoming too sharp.
# - A causal mask stops each word from seeing the words that come after it.
# - Multi-head attention runs several heads at once with one reshape, and matches PyTorch.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** in the tiny example, which word does "cat" pay the most attention to? Why?
# 2. **Core:** write a sliding-window mask, where each word sees only the last `w` words.
# 3. **Stretch:** add a distance penalty to the scores, so far-away words count less.
#
# ## Further reading
#
# - [Courses and books](../../docs/resources.md#1-courses-books-playbooks): Chapter 3 of
#   *Build a Large Language Model (From Scratch)*, and the CS336 attention lecture.
# - [Minimal codebases](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line):
#   attention inside nanoGPT and nanochat.
# - [Core reading list](../../docs/resources.md#14-core-reading-list-in-order): "Attention Is
#   All You Need", the paper that started it all.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
