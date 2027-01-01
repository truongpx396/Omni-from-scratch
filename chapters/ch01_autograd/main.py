# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 01: Tensors, autograd and the training loop
#
# **In one sentence:** you will build the engine that lets a neural network learn, then train a
# tiny network with it.
#
# **Everyday analogy:** think of tuning a guitar. You pluck a string, hear how far off it is, and
# turn the peg a little in the right direction. Training repeats that, for millions of pegs.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Inputs] --> B[Network]
#     B --> C[Loss]
#     C --> D[Gradients]
#     D --> E[Update weights]
#     E --> B
#     classDef raw fill:#d9f2d9,stroke:#2e7d32
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef loss fill:#ffd6d6,stroke:#c62828
#     classDef step fill:#dbe9ff,stroke:#1565c0
#     class A raw
#     class B model
#     class C loss
#     class D,E step
# ```
#
# A **gradient** tells each weight which way to move to make the loss smaller. You will write the
# code that computes gradients by hand. This is called **automatic differentiation**, or
# **autograd** for short. Then you will see that PyTorch does exactly the same thing, only faster.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | use tensors; compute a derivative by hand; build an autograd engine; train a network; learn four debugging habits |
# | **You need** | Python. Appendix A (PyTorch primer) helps but is not required. |
# | **Reading time** | about 60 minutes |
# | **Compute** | about 10 seconds on a laptop CPU. No GPU needed. |
# | **Tracks** | required for every track |

# %% [markdown]
# ## Setup
#
# We need PyTorch and Python's own `math` and `random` modules. The seeds make your numbers match
# the expected outputs.

# %%
import math
import random
import time

import torch
import torch.nn as nn

random.seed(0)
torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)

# %% [markdown]
# ## 1. Tensors in five minutes
#
# A **tensor** is a grid of numbers. A single number has shape `()`. A list has shape `(3,)`. A
# table with 3 rows and 4 columns has shape `(3, 4)`.
#
# **Broadcasting** lets you combine tensors of different shapes. A column of 3 numbers plus a row
# of 4 numbers gives a 3 × 4 table. Each cell is "its row's number plus its column's number".

# %%
col = torch.tensor([[0.0], [10.0], [20.0]])  # shape (3, 1)
row = torch.tensor([[1.0, 2.0, 3.0, 4.0]])    # shape (1, 4)
table = col + row                              # shape (3, 4)
print(table)
print(table.shape)

# %% [markdown]
# **Expected output**
#
# ```text
# tensor([[ 1.,  2.,  3.,  4.],
#         [11., 12., 13., 14.],
#         [21., 22., 23., 24.]])
# torch.Size([3, 4])
# ```
#
# Check one cell by hand: row 2 is 10, column 3 is 3, so the cell is 13. Most shape bugs in deep
# learning are broadcasting surprises, so always print shapes when unsure.

# %% [markdown]
# ## 2. A derivative by hand
#
# Take a tiny formula: *f = a · b + c*, with a = 2, b = −3 and c = 10. So f = 2 · (−3) + 10 = 4.
#
# A **derivative** answers: "if I nudge this input a little, how much does f move?"
#
# - Nudge a: f moves by b per unit of a. So df/da = b = −3.
# - Nudge b: f moves by a. So df/db = a = 2.
# - Nudge c: f moves one for one. So df/dc = 1.
#
# Let us confirm by actually nudging each input by a tiny amount h.

# %%
def f(a, b, c):
    """The tiny formula from the text."""
    return a * b + c


h = 1e-6
a, b, c = 2.0, -3.0, 10.0
print("f =", f(a, b, c))
print("df/da ≈", round((f(a + h, b, c) - f(a, b, c)) / h, 4))
print("df/db ≈", round((f(a, b + h, c) - f(a, b, c)) / h, 4))
print("df/dc ≈", round((f(a, b, c + h) - f(a, b, c)) / h, 4))

# %% [markdown]
# **Expected output**
#
# ```text
# f = 4.0
# df/da ≈ -3.0
# df/db ≈ 2.0
# df/dc ≈ 1.0
# ```
#
# Nudging works, but it needs one extra run per input. A network has millions of inputs. We need
# a way to get every derivative from a single backward pass.

# %% [markdown]
# ## 3. A number that remembers how it was made
#
# The trick is to make each number remember which numbers made it, and how. We call this object a
# `Value`. When you write `a * b`, the result knows it came from `a` and `b` by multiplication.
#
# Each operation also stores a small function, `_backward`. It knows the local rule. For example,
# for `out = a + b`, the gradient flows to `a` and `b` unchanged. For `out = a * b`, `a` gets
# `b` times the gradient of `out`, and `b` gets `a` times it.
#
# This cell becomes part of the shared library, in `omni/autograd/value.py`.

# %% tags=["export=omni/autograd/value.py"]
import math


class Value:
    """A scalar that remembers how it was computed, so it can compute gradients."""

    def __init__(self, data, children=(), op=""):
        self.data = float(data)
        self.grad = 0.0  # d(final output) / d(this value), filled in by backward()
        self._backward = lambda: None
        self._prev = set(children)
        self._op = op

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            """Addition passes the gradient through unchanged."""
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            """Each input gets the other input times the output's gradient."""
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

# %% [markdown]
# Notice the `+=` in every `_backward`. A value can be used twice, like `a + a`. Then gradient
# arrives from both uses, and we must add them up.
#
# ## 4. The backward pass
#
# To get every gradient, we walk the graph from the output back to the inputs. The **chain rule**
# says: a value's gradient is the sum of what each later use sends back.
#
# The order matters. We may only call a value's `_backward` after every later value has finished.
# A **topological sort** gives exactly that order. We build it with a depth-first walk.

# %% tags=["export=omni/autograd/value.py"]
def backward(self):
    """Fill in .grad for every value that this one depends on."""
    order, seen = [], set()

    def visit(v):
        """Add v after everything it depends on (depth-first)."""
        if v not in seen:
            seen.add(v)
            for child in v._prev:
                visit(child)
            order.append(v)

    visit(self)
    self.grad = 1.0  # d(output)/d(output) = 1
    for v in reversed(order):
        v._backward()


Value.backward = backward

# %% [markdown]
# Now run it on the formula from section 2. One backward pass should give all three derivatives.

# %%
a, b, c = Value(2.0), Value(-3.0), Value(10.0)
f_value = a * b + c
f_value.backward()
print(f_value)
print("df/da =", a.grad, " df/db =", b.grad, " df/dc =", c.grad)

# %% [markdown]
# **Expected output**
#
# ```text
# Value(data=4.0000, grad=1.0000)
# df/da = -3.0  df/db = 2.0  df/dc = 1.0
# ```
#
# These match your hand calculation exactly.

# %% [markdown]
# ## 5. More operations
#
# A network needs a few more operations. Each one only needs its forward formula and its local
# derivative:
#
# - power `x ** k`: derivative k · x^(k−1);
# - `tanh(x)`: derivative 1 − tanh(x)²;
# - `exp(x)`: derivative exp(x);
# - `relu(x) = max(0, x)`: derivative 1 if x > 0, else 0.
#
# Subtraction and division are built from these, so they need no new rules.

# %% tags=["export=omni/autograd/value.py"]
def _unary(x, data, op, local_grad):
    """Make a one-input result whose local derivative is local_grad."""
    out = Value(data, (x,), op)

    def _backward():
        """Chain rule: local derivative times the output's gradient."""
        x.grad += local_grad * out.grad

    out._backward = _backward
    return out


Value.__pow__ = lambda x, k: _unary(x, x.data**k, f"**{k}", k * x.data ** (k - 1))
Value.tanh = lambda x: _unary(x, math.tanh(x.data), "tanh", 1 - math.tanh(x.data) ** 2)
Value.exp = lambda x: _unary(x, math.exp(x.data), "exp", math.exp(x.data))
Value.relu = lambda x: _unary(x, max(0.0, x.data), "relu", float(x.data > 0))
Value.__neg__ = lambda x: x * -1
Value.__sub__ = lambda x, y: x + (-y)
Value.__truediv__ = lambda x, y: x * y**-1
Value.__radd__ = lambda x, y: x + y
Value.__rmul__ = lambda x, y: x * y
Value.__rsub__ = lambda x, y: Value(y) - x
Value.__rtruediv__ = lambda x, y: Value(y) / x

# %% [markdown]
# ## 6. Test against a reference
#
# Never trust your own code just because it runs. We build a messier formula with every
# operation, then compute the same gradients with PyTorch. Using 64-bit numbers keeps rounding
# out of the comparison.

# %%
x1, x2 = Value(1.5), Value(-0.5)
out = ((x1 * x2 + x1**2).tanh() + (x2 - x1).exp() / 3 + (x1 - 1).relu()) * 2
out.backward()

t1 = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
t2 = torch.tensor(-0.5, dtype=torch.float64, requires_grad=True)
t_out = ((t1 * t2 + t1**2).tanh() + (t2 - t1).exp() / 3 + (t1 - 1).relu()) * 2
t_out.backward()

ok = abs(x1.grad - t1.grad.item()) < 1e-9 and abs(x2.grad - t2.grad.item()) < 1e-9
print(f"ours:  {x1.grad:.6f} {x2.grad:.6f}")
print(f"torch: {t1.grad.item():.6f} {t2.grad.item():.6f}")
print("gradients match PyTorch:", ok)

# %% [markdown]
# **Expected output**
#
# ```text
# ours:  2.813310 0.632343
# torch: 2.813310 0.632343
# gradients match PyTorch: True
# ```
#
# The chapter tests repeat this check on 50 random formulas. Run them with
# `uv run pytest chapters/ch01_autograd/tests`.

# %% [markdown]
# ## 7. A neuron, a layer, a network
#
# A **neuron** multiplies each input by a weight, adds them up with a bias, and squashes the
# result with `tanh`. A **layer** is several neurons side by side. A **multi-layer perceptron
# (MLP)** is several layers in a row.
#
# Every weight is a `Value`, so the network can compute its own gradients. This cell becomes
# `omni/autograd/nn.py`.

# %% tags=["export=omni/autograd/nn.py"]
import random

from omni.autograd.value import Value


class Module:
    """Base class: anything with parameters that can reset its gradients."""

    def parameters(self):
        """All trainable Values."""
        return []

    def zero_grad(self):
        """Set every gradient to zero before the next backward pass."""
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    """Weighted sum of the inputs plus a bias, optionally squashed by tanh."""

    def __init__(self, n_inputs, nonlinear=True):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.b = Value(0.0)
        self.nonlinear = nonlinear

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x, strict=True)), self.b)
        return act.tanh() if self.nonlinear else act

    def parameters(self):
        """Weights and bias."""
        return self.w + [self.b]

# %% [markdown]
# A layer runs several neurons on the same input. The network chains layers. The last layer has
# no `tanh`, so it can output any number.

# %% tags=["export=omni/autograd/nn.py"]
class Layer(Module):
    """Several neurons that read the same inputs."""

    def __init__(self, n_inputs, n_outputs, nonlinear=True):
        self.neurons = [Neuron(n_inputs, nonlinear) for _ in range(n_outputs)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        """Every neuron's parameters."""
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    """Layers in a row. MLP(3, [4, 4, 1]) maps 3 inputs to 1 output."""

    def __init__(self, n_inputs, sizes):
        dims = [n_inputs] + sizes
        self.layers = [Layer(dims[i], dims[i + 1], nonlinear=i < len(sizes) - 1)
                       for i in range(len(sizes))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        """Every layer's parameters."""
        return [p for layer in self.layers for p in layer.parameters()]

# %% [markdown]
# ## 8. Train it
#
# Here is the whole recipe. It is the same for a 4-point toy and for a giant language model:
#
# 1. **Forward:** run the inputs through the network.
# 2. **Loss:** measure how wrong the outputs are. We use squared error.
# 3. **Backward:** zero the gradients, then run the **backward pass**.
# 4. **Update:** move each weight a small step against its gradient.
#
# The step size is the **learning rate**. Our data is four points with targets 1, −1, −1, 1.

# %%
from omni.autograd.nn import MLP  # the library copy of the classes above

random.seed(0)
net = MLP(3, [4, 4, 1])
xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]

value_losses = []
for step in range(50):
    preds = [net(x) for x in xs]
    loss = sum(((p - y) ** 2 for p, y in zip(preds, ys, strict=True)), Value(0.0))
    net.zero_grad()
    loss.backward()
    for p in net.parameters():
        p.data -= 0.05 * p.grad
    value_losses.append(loss.data)
    if step % 10 == 0 or step == 49:
        print(f"step {step:2d}  loss {loss.data:.4f}")
print("predictions:", [round(net(x).data, 2) for x in xs])

# %% [markdown]
# **Expected output**
#
# ```text
# step  0  loss 3.5464
# step 10  loss 0.0013
# step 20  loss 0.0005
# step 30  loss 0.0003
# step 40  loss 0.0001
# step 49  loss 0.0001
# predictions: [1.0, -1.0, -1.0, 0.99]
# ```
#
# The loss falls, and the predictions approach the targets. You just trained a neural network
# with an engine you wrote yourself.

# %% [markdown]
# ## 9. The efficient version: PyTorch tensors
#
# Our `Value` engine handles one number at a time, in Python. PyTorch does the same math on whole
# tensors at once, in fast compiled code. The training loop looks almost the same. Here is a
# helper that builds a tensor MLP of any size.

# %% tags=["summary"]
import math

import torch
import torch.nn as nn


def make_mlp(n_in, hidden, n_layers, n_out):
    """A tensor MLP: n_layers hidden layers of width `hidden`, each followed by tanh."""
    layers, width = [], n_in
    for _ in range(n_layers):
        layers += [nn.Linear(width, hidden), nn.Tanh()]
        width = hidden
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)

# %% [markdown]
# Now compare speed. Both versions do one forward and backward pass over 200 points with the same
# network size.

# %%
random.seed(0)
points = [[random.uniform(-1, 1) for _ in range(3)] for _ in range(200)]

start = time.perf_counter()
net = MLP(3, [16, 16, 1])
total = sum((net(x) ** 2 for x in points), Value(0.0))
total.backward()
t_value = time.perf_counter() - start

start = time.perf_counter()
tnet = make_mlp(3, 16, 2, 1)
(tnet(torch.tensor(points)) ** 2).sum().backward()
t_torch = time.perf_counter() - start
print(f"Value engine: {t_value * 1000:.0f} ms   PyTorch: {t_torch * 1000:.1f} ms")
print(f"PyTorch is about {t_value / t_torch:.0f}x faster")

# %% [markdown]
# **Expected output** (measured on an Apple Silicon laptop CPU; your timings will differ)
#
# ```text
# Value engine: 846 ms   PyTorch: 7.3 ms
# PyTorch is about 116x faster
# ```
#
# Same math, very different speed. From now on we use PyTorch tensors. Now you know what
# `loss.backward()` does inside.

# %% [markdown]
# ## 10. Four debugging habits
#
# Machine learning bugs rarely crash. They make the model learn a little worse, quietly. These four
# habits catch most of them.
#
# **Habit 1: check the loss at the start.** A fresh classifier should be unsure. With C classes, a
# fair guess gives each class probability 1/C. Its **cross-entropy loss** is then −ln(1/C) = ln C.
# For 3 classes that is ln 3 ≈ 1.0986.

# %%
torch.manual_seed(0)
model = make_mlp(n_in=2, hidden=32, n_layers=2, n_out=3)
with torch.no_grad():
    model[-1].weight.mul_(0.01)  # small last layer: outputs start near zero
x = torch.randn(256, 2)
y = torch.randint(0, 3, (256,))
start_loss = nn.functional.cross_entropy(model(x), y).item()
print(f"loss at start: {start_loss:.4f}   expected about ln(3) = {math.log(3):.4f}")

# %% [markdown]
# **Expected output**
#
# ```text
# loss at start: 1.0969   expected about ln(3) = 1.0986
# ```
#
# If your starting loss is much higher, the model is confidently wrong before it has learned
# anything. Shrink the last layer's weights, as above.
#
# **Habit 2: assert shapes.** One line can save an hour. Write `assert logits.shape == (batch,
# classes)` right after the forward pass.
#
# **Habit 3: overfit one tiny batch.** A working model can memorize 8 examples. If it cannot, there
# is a bug. The chapter test `tests/test_overfit.py` does exactly this.
#
# **Habit 4: check gradients numerically.** Compare autograd with the nudge method from section 2.

# %%
w = torch.randn(4, dtype=torch.float64, requires_grad=True)
loss_fn = lambda v: (v.tanh() ** 2).sum()  # noqa: E731  (a tiny function to test)
loss_fn(w).backward()

h = 1e-6
numeric = torch.zeros(4, dtype=torch.float64)
for i in range(4):
    bumped = w.detach().clone()
    bumped[i] += h
    numeric[i] = (loss_fn(bumped) - loss_fn(w.detach())) / h
print("largest difference:", f"{(numeric - w.grad).abs().max().item():.1e}")

# %% [markdown]
# **Expected output** (any value below 1e-4 is a pass)
#
# ```text
# largest difference: 8.3e-07
# ```

# %% [markdown]
# ## 11. The whole chapter in one command
#
# The function below trains a tensor MLP to separate two interleaved spirals. This is a classic
# test that a straight line cannot solve. It reads its sizes from a config file and goes into
# `summary.py`, so you can run `python summary.py --config configs/smoke.toml`.

# %% tags=["summary"]
def make_spirals(n, seed=0):
    """n points on two interleaved spirals in 2-D, labelled 0 and 1."""
    g = torch.Generator().manual_seed(seed)
    t = torch.rand(n, generator=g) * 3 * math.pi
    label = torch.randint(0, 2, (n,), generator=g)
    sign = 1 - 2 * label.float()
    xy = torch.stack([t * torch.cos(t) * sign, t * torch.sin(t) * sign], dim=1) / 10
    return xy + 0.02 * torch.randn(n, 2, generator=g), label


def main(argv=None):
    """Train an MLP on two spirals at the sizes in a config file; print loss and accuracy."""
    import argparse

    from omni.core.config import load_config
    from omni.core.seed import seed_everything

    parser = argparse.ArgumentParser(description="Chapter 01: tensors, autograd, training loop")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.run.seed)
    x, y = make_spirals(cfg.train.batch_size, seed=cfg.run.seed)
    model = make_mlp(2, cfg.model.d_model, cfg.model.n_layers, 2)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.optim.lr)
    for step in range(cfg.train.max_steps + 1):
        loss = nn.functional.cross_entropy(model(x), y)
        if step % cfg.log.every_steps == 0:
            print(f"step {step:5d}  loss {loss.item():.4f}")
        opt.zero_grad()
        loss.backward()
        opt.step()
    accuracy = (model(x).argmax(dim=1) == y).float().mean().item()
    print(f"start loss should be near ln(2) = {math.log(2):.4f}; accuracy: {accuracy:.3f}")

# %% [markdown]
# Run it here with the smoke config.

# %%
main(["--config", "configs/smoke.toml"])

# %% [markdown]
# **Expected output** (the exact numbers may differ slightly between machines)
#
# ```text
# step     0  loss 0.6892
# step   200  loss 0.0409
# step   400  loss 0.0108
# step   600  loss 0.0085
# step   800  loss 0.0078
# step  1000  loss 0.0075
# start loss should be near ln(2) = 0.6931; accuracy: 0.996
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | Loss goes down, then explodes | Learning rate too high | Divide the learning rate by 3 and try again |
# | Gradients keep growing every step | Forgot to zero the gradients | Call `zero_grad()` before `backward()` |
# | A value used twice gets the wrong gradient | Used `=` instead of `+=` in `_backward` | Always add incoming gradients |
# | Starting loss far above ln C | Last layer outputs are too large at the start | Shrink the last layer's weights |
# | Shapes "work" but results are wrong | Silent broadcasting | Print shapes and add `assert` lines |

# %% [markdown]
# ## Scale-up path
#
# - **At 10× the data:** you cannot fit everything in one step. Train on small random
#   **batches** instead (Chapter 05).
# - **At 100× the model:** use a graphics card, faster number formats and a smarter optimizer
#   (Chapter 08).
# - **For language:** the same loop trains a transformer. Only the network and the data change
#   (Chapters 03 to 05).

# %% [markdown]
# ## Recap
#
# - A gradient tells each weight which way to move to lower the loss.
# - Autograd records how every number was made, then walks back once to get all gradients.
# - Training repeats forward, loss, zero gradients, backward and update.
# - PyTorch does the same math as our engine, about a hundred times faster.
# - Check the starting loss, assert shapes, overfit a tiny batch and check gradients numerically.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** add a `sigmoid` operation to `Value`.
# 2. **Core:** compute the gradient of softmax plus cross-entropy by hand, and check it.
# 3. **Stretch:** write a general numerical gradient checker.
#
# ## Further reading
#
# - [Courses and books](../../docs/resources.md#1-courses-books-playbooks): Karpathy's "Neural
#   Networks: Zero to Hero" builds the same engine, called micrograd, on video.
# - [Minimal codebases](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line):
#   small projects whose training loops look just like this one.
# - [Core reading list](../../docs/resources.md#14-core-reading-list-in-order): where the
#   architecture you will train later comes from.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
