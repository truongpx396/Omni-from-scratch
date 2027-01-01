# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 04: A GPT model from scratch
#
# **In one sentence:** you will stack attention and small networks into a complete language model,
# count its size, and make it write.
#
# **Everyday analogy:** think of a relay team writing a story. Each runner reads what came before,
# adds a little understanding, and passes it on. The last runner guesses the next word.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Token ids] --> B[Embeddings]
#     B --> C[Block x N]
#     C --> D[Final norm]
#     D --> E[Next-token scores]
#     E --> F[Sample a token]
#     classDef stored fill:#d4f1f1,stroke:#00838f
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A stored
#     class B,C,D model
#     class E,F out
# ```
#
# This is the architecture of the Generative Pre-trained Transformer (GPT) family. You will build
# it with the attention layer from Chapter 03, and prove it can run OpenAI's real GPT-2 weights.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | build embeddings, layer normalization and the feed-forward block; assemble a GPT; count parameters and FLOPs; generate text four ways |
# | **You need** | Chapter 03 (attention). Chapter 02 (tokenizer) for the last section. |
# | **Reading time** | about 60 minutes |
# | **Compute** | about 20 seconds on a laptop CPU. No GPU needed. |
# | **Tracks** | required for every track |

# %% [markdown]
# ## Setup
#
# We need PyTorch. The seed makes your numbers match the expected outputs.

# %%
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)

# %% [markdown]
# ## 1. Embeddings: from ids to vectors
#
# A token id is just a number, like 2. The model needs a vector for it. An **embedding table** is a
# grid with one row per token. Looking up token 2 means taking row 2.
#
# Word order matters too, so we add a second table with one row per **position**. The input to
# the model is token row plus position row.

# %%
tok_table = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  # 3 tokens, 2 numbers each
pos_table = torch.tensor([[0.1, 0.1], [0.2, 0.2]])              # 2 positions
ids = torch.tensor([2, 1])                                       # "token 2, then token 1"
x = tok_table[ids] + pos_table[torch.arange(2)]
print(x)

# %% [markdown]
# **Expected output**
#
# ```text
# tensor([[0.1000, 1.1000],
#         [1.2000, 0.2000]])
# ```
#
# Row 0 is token 2's row [0, 1] plus position 0's row [0.1, 0.1]. During training both tables are
# learned, like any other weight.

# %% [markdown]
# ## 2. Layer normalization
#
# Numbers inside a deep network can drift to very large or very small sizes. **Layer
# normalization** resets each vector to mean 0 and spread 1, then lets the model rescale it with
# two learned vectors.
#
# By hand, for [1, 2, 3]: the mean is 2. The spread (standard deviation) is √(2/3) ≈ 0.8165.
# So the result is [−1/0.8165, 0, 1/0.8165] = [−1.2247, 0, 1.2247].

# %%
v = torch.tensor([[1.0, 2.0, 3.0]])
manual = (v - v.mean(-1, keepdim=True)) / torch.sqrt(v.var(-1, unbiased=False, keepdim=True) + 1e-5)
print("by hand: ", manual)
print("PyTorch: ", nn.LayerNorm(3)(v).detach())

# %% [markdown]
# **Expected output**
#
# ```text
# by hand:  tensor([[-1.2247,  0.0000,  1.2247]])
# PyTorch:  tensor([[-1.2247,  0.0000,  1.2247]])
# ```

# %% [markdown]
# ## 3. The feed-forward block
#
# Attention mixes information between positions. The **feed-forward block** then thinks about each
# position on its own. It widens the vector four times, applies a smooth curve called the
# Gaussian error linear unit (GELU), and narrows it back.
#
# GPT-2 uses a fast approximation of GELU based on `tanh`. We use the same one, so we can load
# its weights later.
#
# The model's pieces go into the shared library, `omni/nn/gpt.py`. The settings live in a small
# `GPTConfig` record.

# %% tags=["export=omni/nn/gpt.py"]
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.nn.attention import MultiHeadAttention


@dataclass
class GPTConfig:
    """Shape of a GPT model. The defaults are GPT-2 small (124M parameters)."""

    vocab_size: int = 50257
    seq_len: int = 1024  # longest context the model can read
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    dropout: float = 0.0
    fused_attention: bool = True  # PyTorch's fast kernel; same math as ours

    @classmethod
    def from_config(cls, cfg):
        """Build from an omni stage config (model.* and data.seq_len)."""
        m = cfg.model
        return cls(m.vocab_size, cfg.data.seq_len, m.d_model, m.n_layers, m.n_heads, m.dropout,
                   cfg.precision.attention == "sdpa")

# %% [markdown]
# Now the feed-forward block itself. It is three lines of math.

# %% tags=["export=omni/nn/gpt.py"]
class MLP(nn.Module):
    """Feed-forward block: widen 4x, GELU, narrow back."""

    def __init__(self, c):
        super().__init__()
        self.fc = nn.Linear(c.d_model, 4 * c.d_model)
        self.proj = nn.Linear(4 * c.d_model, c.d_model)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        """Widen, apply GELU, narrow, drop out."""
        return self.drop(self.proj(F.gelu(self.fc(x), approximate="tanh")))

# %% [markdown]
# ## 4. The transformer block
#
# A **block** is attention followed by the feed-forward network. Two details make deep stacks
# trainable:
#
# - **Residual connections:** each part adds its result to its input, `x = x + part(x)`. The
#   original signal always has a direct path through the stack.
# - **Pre-normalization:** each part sees a normalized copy of `x`, but adds back to the raw `x`.
#
# The model then stacks blocks, adds a final normalization, and turns each vector into one score
# per token in the vocabulary. These scores are the **logits**.

# %% tags=["export=omni/nn/gpt.py"]
class Block(nn.Module):
    """Pre-norm transformer block: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, c):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d_model)
        self.attn = MultiHeadAttention(c.d_model, c.n_heads, c.dropout, causal=True,
                                       fused=c.fused_attention)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.mlp = MLP(c)

    def forward(self, x):
        """Attention, then feed-forward, each added back to x."""
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

# %% [markdown]
# The full model: embeddings in, a stack of blocks, a final norm, and the scores out.

# %% tags=["export=omni/nn/gpt.py"]
class GPT(nn.Module):
    """Embeddings, a stack of blocks, a final norm, and a head tied to the token embeddings."""

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.pos_emb = nn.Embedding(c.seq_len, c.d_model)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying: one table for reading and writing
        self.apply(self._init_weights)

    def forward(self, idx, targets=None):
        """idx: (batch, tokens) ids -> (logits, loss). Loss is None without targets."""
        positions = torch.arange(idx.shape[1], device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())

# %% [markdown]
# Two last details. **Weight tying** reuses the token embedding table as the output layer. It saves
# many parameters, and words that are read alike are also written alike.
#
# The starting weights matter too. GPT-2 starts weights as small random numbers. It shrinks the
# layers that add into the residual path a bit more, because many of them add up.

# %% tags=["export=omni/nn/gpt.py"]
def _init_weights(self, module):
    """GPT-2 style start: normal(0, 0.02); residual output layers scaled by 1/sqrt(2 * layers)."""
    if isinstance(module, nn.Linear):
        std = 0.02
        if module in {b.attn.out for b in self.blocks} | {b.mlp.proj for b in self.blocks}:
            std /= math.sqrt(2 * self.config.n_layers)
        nn.init.normal_(module.weight, 0.0, std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, 0.0, 0.02)


GPT._init_weights = _init_weights

# %% [markdown]
# Build a tiny GPT and run it. A fresh model should be unsure: its loss should be near
# ln(vocabulary size), the loss of a fair guess (Chapter 01, habit 1).

# %%
from omni.nn.gpt import GPT, GPTConfig  # the library copy

tiny_cfg = GPTConfig(vocab_size=100, seq_len=16, d_model=32, n_layers=2, n_heads=4)
model = GPT(tiny_cfg)
idx = torch.randint(0, 100, (2, 16))
targets = torch.randint(0, 100, (2, 16))  # random "next tokens", unrelated to the input
logits, loss = model(idx, targets)
print("logits shape:", tuple(logits.shape))
print(f"loss at start: {loss.item():.3f}   ln(100) = {math.log(100):.3f}")

# %% [markdown]
# **Expected output**
#
# ```text
# logits shape: (2, 16, 100)
# loss at start: 4.588   ln(100) = 4.605
# ```

# %% [markdown]
# ## 5. Counting parameters
#
# How big is a GPT? Add up every learned number, per part:
#
# - token embeddings: vocabulary × d; position embeddings: context × d;
# - each block: attention 4d² + 4d, feed-forward 8d² + 5d, two norms 4d. That is 12d² + 13d;
# - the final norm: 2d. The output layer is tied, so it adds nothing.
#
# For GPT-2 small (vocabulary 50,257, context 1,024, d = 768, 12 blocks) that gives 124,439,808.

# %% tags=["export=omni/nn/gpt.py"]
def param_count(c):
    """Number of parameters from the formula (tied output layer counted once)."""
    d = c.d_model
    return c.vocab_size * d + c.seq_len * d + c.n_layers * (12 * d * d + 13 * d) + 2 * d


def flops_per_token(c, training=True):
    """Matmul FLOPs per token: 2 per weight, plus attention; training costs 3x the forward pass."""
    weights = c.n_layers * 12 * c.d_model * c.d_model + c.vocab_size * c.d_model
    forward = 2 * weights + 4 * c.n_layers * c.d_model * c.seq_len
    return 3 * forward if training else forward

# %% [markdown]
# Check the formula against PyTorch's own count, for the tiny model and for GPT-2 small.

# %%
from omni.nn.gpt import flops_per_token, param_count

gpt2_cfg = GPTConfig()  # GPT-2 small
gpt2 = GPT(gpt2_cfg)
numel = sum(p.numel() for p in gpt2.parameters())
print(f"GPT-2 small: formula {param_count(gpt2_cfg):,}  counted {numel:,}")
print("parameters match the formula:", numel == param_count(gpt2_cfg))
print(f"training FLOPs per token: {flops_per_token(gpt2_cfg) / 1e9:.2f} billion")

# %% [markdown]
# **Expected output**
#
# ```text
# GPT-2 small: formula 124,439,808  counted 124,439,808
# parameters match the formula: True
# training FLOPs per token: 0.85 billion
# ```
#
# **Floating-point operations (FLOPs)** are single multiplies or adds. Training on one token costs
# about six times the parameter count. That rule of thumb lets you budget any run (Chapter 09).

# %% [markdown]
# ## 6. Making the model write
#
# The model gives one score per token. To write, we turn the last position's scores into
# probabilities, pick one token, append it, and repeat. How we pick changes the style:
#
# - **Greedy:** always the top token. Safe but repetitive.
# - **Temperature:** divide scores by t before softmax. Below 1 is bolder; above 1 is more random.
# - **Top-k:** keep only the k best tokens.
# - **Top-p:** keep the smallest set of tokens whose probabilities add up to p.
#
# Try it on four scores [2, 1, 0.5, −1] that you can follow by hand.

# %%
scores = torch.tensor([2.0, 1.0, 0.5, -1.0])
for t in [0.5, 1.0, 2.0]:
    print(f"temperature {t}: {torch.softmax(scores / t, dim=-1)}")

# %% [markdown]
# **Expected output**
#
# ```text
# temperature 0.5: tensor([0.8420, 0.1140, 0.0419, 0.0021])
# temperature 1.0: tensor([0.6095, 0.2242, 0.1360, 0.0303])
# temperature 2.0: tensor([0.4344, 0.2635, 0.2052, 0.0969])
# ```
#
# With top-p = 0.8 at temperature 1, the kept set is the first two tokens: 0.6095 + 0.2242 = 0.83.
# The sampling code goes into `omni/nn/sampling.py`.

# %% tags=["export=omni/nn/sampling.py"]
import torch


def sample_next(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    """Pick one token id per row of logits (batch, vocab). temperature=0 means greedy."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, logits.shape[-1])).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, order = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        drop = probs.cumsum(dim=-1) - probs >= top_p  # everything after reaching p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    if generator is not None and generator.device != probs.device:
        # A seeded CPU generator with a model on a GPU: sample where the generator lives.
        picked = torch.multinomial(probs.to(generator.device), 1, generator=generator)
        return picked.to(probs.device)
    return torch.multinomial(probs, num_samples=1, generator=generator)

# %% [markdown]
# Generation repeats that step. The model can only read `seq_len` tokens, so we crop the context
# to the most recent ones. `stream` hands out tokens one at a time, which a chat interface needs.

# %% tags=["export=omni/nn/sampling.py"]
@torch.no_grad()
def stream(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, eos_id=None,
           generator=None):
    """Yield new token ids one at a time (batch size 1), stopping early at eos_id."""
    idx = idx.to(next(model.parameters()).device)  # the prompt goes where the model is
    for _ in range(max_new_tokens):
        context = idx[:, -model.config.seq_len:]
        logits, _ = model(context)
        nxt = sample_next(logits[:, -1, :], temperature, top_k, top_p, generator)
        idx = torch.cat([idx, nxt], dim=1)
        yield nxt.item() if nxt.numel() == 1 else nxt
        if eos_id is not None and nxt.numel() == 1 and nxt.item() == eos_id:
            return


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, generator=None):
    """Return idx extended by max_new_tokens sampled tokens (any batch size)."""
    idx = idx.to(next(model.parameters()).device)  # the prompt goes where the model is
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -model.config.seq_len:])
        nxt = sample_next(logits[:, -1, :], temperature, top_k, top_p, generator)
        idx = torch.cat([idx, nxt], dim=1)
    return idx

# %% [markdown]
# Let the untrained tiny model write 20 tokens. Expect nonsense: it has learned nothing yet.

# %%
from omni.nn.sampling import generate

out = generate(model.eval(), torch.zeros(1, 1, dtype=torch.long), max_new_tokens=20, top_k=10)
print(out.tolist())

# %% [markdown]
# **Expected output**
#
# ```text
# [[0, 60, 94, 77, 5, 45, 46, 79, 53, 79, 64, 31, 64, 10, 33, 78, 41, 7, 17, 58, 12]]
# ```
#
# Random ids, as expected. Chapter 05 trains this model until the ids form sentences.

# %% [markdown]
# ## 7. Test against a reference
#
# Is our GPT really GPT-2? The test `tests/test_reference.py::test_gpt2_logits_match_transformers`
# loads OpenAI's GPT-2 small weights into our model. Then it compares our scores with the Hugging
# Face `transformers` implementation. They agree within 0.001 on scores around 100 in size, which
# is ordinary 32-bit rounding.
#
# That test downloads 500 MB, so it is marked `net` and skipped by default. Run it with
# `uv run pytest chapters/ch04_gpt -m net`. The weight-copying code is below. GPT-2 stores its
# linear layers transposed, so most weights need a `.T`.

# %% tags=["export=omni/nn/gpt.py"]
@torch.no_grad()
def load_gpt2_state_dict(model, sd):
    """Copy a Hugging Face GPT2LMHeadModel state_dict into our GPT (same shapes as GPT-2)."""
    model.tok_emb.weight.copy_(sd["transformer.wte.weight"])
    model.pos_emb.weight.copy_(sd["transformer.wpe.weight"])
    for i, b in enumerate(model.blocks):
        p = f"transformer.h.{i}."
        pairs = [(b.ln1, "ln_1", False), (b.ln2, "ln_2", False), (b.attn.qkv, "attn.c_attn", True),
                 (b.attn.out, "attn.c_proj", True), (b.mlp.fc, "mlp.c_fc", True),
                 (b.mlp.proj, "mlp.c_proj", True)]
        for layer, name, transpose in pairs:
            w = sd[p + name + ".weight"]
            layer.weight.copy_(w.T if transpose else w)
            layer.bias.copy_(sd[p + name + ".bias"])
    model.ln_f.weight.copy_(sd["transformer.ln_f.weight"])
    model.ln_f.bias.copy_(sd["transformer.ln_f.bias"])

# %% [markdown]
# ## 8. The efficient version, measured
#
# Each block can use our attention code or PyTorch's fused kernel (Chapter 03). Here is the speed
# difference for a whole model forward pass.

# %%
def forward_ms(fused, repeats=10):
    """Fastest of several forward passes of a small GPT, in milliseconds (less noisy than avg)."""
    torch.manual_seed(0)
    c = GPTConfig(vocab_size=4096, seq_len=512, d_model=256, n_layers=4, n_heads=8,
                  fused_attention=fused)
    m, x = GPT(c).eval(), torch.randint(0, 4096, (8, 512))
    times = []
    with torch.no_grad():
        m(x)  # warm-up
        for _ in range(repeats):
            start = time.perf_counter()
            m(x)
            times.append(time.perf_counter() - start)
    return min(times) * 1000


naive, fused = forward_ms(False), forward_ms(True)
print(f"naive attention: {naive:.0f} ms   fused: {fused:.0f} ms   speed-up: {naive / fused:.1f}x")

# %% [markdown]
# **Expected output** (measured on an Apple Silicon laptop CPU; your timings will differ)
#
# ```text
# naive attention: 56 ms   fused: 30 ms   speed-up: 1.8x
# ```
#
# The gain is smaller for a whole model than for attention alone, because the feed-forward blocks and
# the output layer also take time. Chapter 08 speeds those up too.

# %% [markdown]
# ## 9. The whole chapter in one command
#
# The function below builds a GPT at the size in a config file and reports its size. It trains a
# tiny tokenizer from Chapter 02 and lets the untrained model write a few words. It goes into
# `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Build a GPT from a config file; print its size and an (untrained) sample."""
    import argparse

    import torch

    from omni.core.config import load_config
    from omni.core.seed import seed_everything
    from omni.nn.gpt import GPT, GPTConfig, flops_per_token, param_count
    from omni.nn.sampling import generate
    from omni.tokenizers.bpe import BPETokenizer

    parser = argparse.ArgumentParser(description="Chapter 04: a GPT model from scratch")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.run.seed)
    text = cfg.resolve(cfg.data.path).read_bytes()[: cfg.data.max_bytes].decode("utf-8", "ignore")
    tok = BPETokenizer.train(text, vocab_size=cfg.model.vocab_size)
    c = GPTConfig.from_config(cfg)
    model = GPT(c).eval()
    print(f"parameters: {param_count(c):,}   training FLOPs per token: {flops_per_token(c):,}")
    start = torch.tensor([tok.encode("The")])
    out = generate(model, start, max_new_tokens=12, top_k=20)
    print("sample:", tok.decode(out[0].tolist()))

# %% [markdown]
# Run it here with the smoke config.

# %%
main(["--config", "configs/smoke.toml"])

# %% [markdown]
# **Expected output**
#
# ```text
# parameters: 136,960   training FLOPs per token: 884,736
# sample: TheZZay�nner�cess L pro<|image|>
# ```
#
# The pieces are real tokens, joined in random order. A "�" appears when a token holds only part of
# a multi-byte character. The next chapter teaches the model which order makes sense.

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | Loss at start far above ln(vocabulary) | Starting weights too large | Use small normal weights (std 0.02), as in `_init_weights` |
# | Error once the text gets long | Position table only has `seq_len` rows | Crop the context to the last `seq_len` tokens |
# | Loading weights gives garbage text | Forgot to transpose GPT-2's linear weights | Transpose `c_attn`, `c_proj` and `c_fc` |
# | Generation repeats the same phrase | Greedy decoding | Sample with temperature, top-k or top-p |
# | Model is 40 million parameters bigger than expected | Output layer not tied | Set `head.weight = tok_emb.weight` |

# %% [markdown]
# ## Scale-up path
#
# - **At 10× the size:** the formula still holds. A 1.5 billion parameter GPT-2 is the same code
#   with d = 1,600 and 48 blocks.
# - **For faster writing:** generation recomputes the whole context for every new token. A
#   key-value (KV) cache removes that waste (Chapter 06).
# - **For modern models:** rotary positions, different norms and gated feed-forward blocks replace
#   GPT-2's choices (Chapter 06).

# %% [markdown]
# ## Recap
#
# - A GPT turns ids into vectors, refines them with blocks, and scores every possible next token.
# - Each block is attention plus a feed-forward network, wrapped in residual connections.
# - The parameter count is about 12 · layers · d², plus the embedding tables.
# - Training costs about six FLOPs per parameter per token.
# - Greedy, temperature, top-k and top-p sampling trade safety against variety.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** change the number of blocks and recount the parameters.
# 2. **Core:** add a repetition penalty to sampling.
# 3. **Stretch:** estimate the training memory of a one-billion-parameter model.
#
# ## Further reading
#
# - [Courses and books](../../docs/resources.md#1-courses-books-playbooks): Chapter 4 of *Build a
#   Large Language Model (From Scratch)*, and Karpathy's "Let's reproduce GPT-2".
# - [Minimal codebases](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line):
#   nanoGPT, whose model file is a close cousin of this one.
# - [Core reading list](../../docs/resources.md#14-core-reading-list-in-order): the GPT-2 and
#   scaling-law papers.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
