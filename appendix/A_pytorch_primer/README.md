<!-- GENERATED from main.py: edit main.py, not this file -->
# Appendix A: PyTorch primer

[Open in Colab](https://colab.research.google.com/github/truongpx396/Omni-from-scratch/blob/main/appendix/A_pytorch_primer/main.ipynb) · [Open in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/truongpx396/Omni-from-scratch/blob/main/appendix/A_pytorch_primer/main.ipynb) (free GPU notebooks)

**In one sentence:** you will learn the six PyTorch tools that every chapter uses, each in a
few lines.

**Everyday analogy:** think of a workshop tour. You will not build furniture yet. You will learn
where the saw, the drill and the clamps are, and how to hold each one safely.

## What you will learn

```mermaid
flowchart LR
    A[Tensors] --> B[Autograd]
    B --> C[Modules]
    C --> D[Data loaders]
    D --> E[Devices]
    E --> F[Saving]
    classDef step fill:#dbe9ff,stroke:#1565c0
    class A,B,C,D,E,F step
```

## At a glance

| | |
|---|---|
| **You will** | make tensors; get gradients; write a module; batch data; pick a device; save and load weights |
| **You need** | basic Python |
| **Your time** | about 1 hour: reading takes about 40 minutes; the rest is running the cells and doing the exercises |
| **Runs on** | a laptop CPU, or a free Colab or Kaggle notebook on a CPU runtime. The smoke run takes about 10 seconds. |
| **Full run** | none: this chapter trains nothing more. |
| **Tracks** | optional for every track; read it if PyTorch is new to you |

## Setup

Import PyTorch and fix the random seed, so your numbers match the expected outputs.

```python
import io

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)
```

## 1. Tensors

A **tensor** is a grid of numbers with a shape and a number type (dtype). Most math works on
whole tensors at once. The `@` sign multiplies matrices.

```python
a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(a.shape, a.dtype)
print(a * 10)       # every element times 10
print(a @ a)        # matrix product: rows times columns
print(a.sum(dim=0)) # add up each column
```

**Expected output**

```text
torch.Size([2, 2]) torch.float32
tensor([[10., 20.],
        [30., 40.]])
tensor([[ 7., 10.],
        [15., 22.]])
tensor([4., 6.])
```

Check one cell of `a @ a` by hand: row 0 times column 0 is 1·1 + 2·3 = 7.

## 2. Autograd

Mark a tensor with `requires_grad=True`, compute something, and call `backward()`. PyTorch then
fills in `.grad`: how much the result changes when that tensor changes. For y = x², the
derivative is 2x, so at x = 3 it is 6.

```python
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2
y.backward()
print("y =", y.item(), " dy/dx =", x.grad.item())
```

**Expected output**

```text
y = 9.0  dy/dx = 6.0
```

Chapter 01 builds this machinery from scratch, so you see exactly how it works.

## 3. Modules

An `nn.Module` bundles weights with the math that uses them. You create the layers in
`__init__` and describe the math in `forward`. PyTorch finds every weight for you.

```python
class TinyNet(nn.Module):
    """Two linear layers with a ReLU in between."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 8)
        self.fc2 = nn.Linear(8, 1)

    def forward(self, x):
        """Map (batch, 2) inputs to (batch, 1) outputs."""
        return self.fc2(torch.relu(self.fc1(x)))


net = TinyNet()
print(net(torch.zeros(3, 2)).shape)
print("parameters:", sum(p.numel() for p in net.parameters()))
```

**Expected output**

```text
torch.Size([3, 1])
parameters: 33
```

By hand: the first layer has 2 × 8 weights plus 8 biases (24). The second has 8 + 1 (9).
Together that is 33.

## 4. Data loaders

A `DataLoader` cuts a dataset into **batches** and can shuffle it each pass. Here we train
`TinyNet` to learn y = x₁ + x₂ from 256 random examples, in batches of 32.

```python
inputs = torch.randn(256, 2)
targets = inputs.sum(dim=1, keepdim=True)
loader = DataLoader(TensorDataset(inputs, targets), batch_size=32, shuffle=True)

opt = torch.optim.Adam(net.parameters(), lr=0.01)
for _ in range(20):  # 20 passes over the data
    for xb, yb in loader:
        loss = ((net(xb) - yb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
print(f"final loss: {loss.item():.4f}")
print("net([1, 2]) =", round(net(torch.tensor([[1.0, 2.0]])).item(), 2))
```

**Expected output** (close values are fine)

```text
final loss: 0.0017
net([1, 2]) = 3.03
```

The network learned to add: 1 + 2 ≈ 3.03.

## 5. Devices

Tensors live on a **device**: the CPU, an Nvidia graphics card (`"cuda"`), or an Apple GPU
(`"mps"`). A model and its inputs must be on the same device. This snippet picks the best one
available.

```python
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
moved = net.to(device)
print("device:", next(moved.parameters()).device.type)
net = net.to("cpu")  # back to the CPU for the rest of this appendix
```

**Expected output**: `cuda`, `mps` or `cpu`, depending on your machine. The curriculum's
`omni.core.device.resolve_device("auto")` does the same choice.

## 6. Saving and loading

A model's **state dict** is a dictionary of all its weights. Save it, then load it into a fresh
model of the same shape. Here we save to memory; on disk you would pass a file name. The
curriculum saves checkpoints in the safetensors format, which cannot run hidden code.

```python
buffer = io.BytesIO()
torch.save(net.state_dict(), buffer)
buffer.seek(0)
copy = TinyNet()
copy.load_state_dict(torch.load(buffer, weights_only=True))
same = all(torch.equal(p, q) for p, q in zip(net.parameters(), copy.parameters(), strict=True))
print("loaded weights equal the originals:", same)
```

**Expected output**

```text
loaded weights equal the originals: True
```

## 7. The whole appendix in one command

The function below repeats the training from section 4 at the size in a config file. It goes into
`summary.py`, so `python summary.py --config configs/smoke.toml` does the same thing.

```python
def main(argv=None):
    """Train a tiny network to add two numbers; print the final loss and one prediction."""
    import argparse

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    from omni.core.config import load_config
    from omni.core.seed import seed_everything

    parser = argparse.ArgumentParser(description="Appendix A: PyTorch primer")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.run.seed)
    net = nn.Sequential(nn.Linear(2, cfg.model.d_model), nn.ReLU(), nn.Linear(cfg.model.d_model, 1))
    x = torch.randn(256, 2)
    loader = DataLoader(TensorDataset(x, x.sum(1, keepdim=True)), batch_size=32, shuffle=True)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.optim.lr)
    for _ in range(cfg.train.max_steps):
        for xb, yb in loader:
            loss = ((net(xb) - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    print(f"final loss: {loss.item():.4f}   1 + 2 = {net(torch.tensor([[1.0, 2.0]])).item():.2f}")
```

Run it here with the smoke config.

```python
main(["--config", "configs/smoke.toml"])
```

**Expected output** (close values are fine)

```text
final loss: 0.0017   1 + 2 = 3.03
```

## Good practices and common pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| `Expected all tensors to be on the same device` | Model on the GPU, data on the CPU | Move both with `.to(device)` |
| Gradients keep growing | Forgot `opt.zero_grad()` | Zero the gradients before every `backward()` |
| `mat1 and mat2 shapes cannot be multiplied` | Wrong input width | Print `x.shape`; match the layer's `in_features` |
| Loading weights fails with missing keys | The model's shape changed | Build the same model before `load_state_dict` |

## Scale-up path

- **Bigger data:** a `DataLoader` with `num_workers` reads batches in the background.
- **Faster math:** 16-bit numbers and compilation (Chapter 08).
- **Many GPUs:** the same modules, wrapped for distributed training (Chapter 10).

## Recap

- Tensors are grids of numbers, and math works on whole tensors at once.
- Autograd fills in gradients when you call `backward()`.
- A module bundles weights with a `forward` method.
- A data loader serves shuffled batches, and a device says where the math runs.
- A state dict holds all the weights, so you can save and reload a model.

## Exercises

[Open the exercises in Colab](https://colab.research.google.com/github/truongpx396/Omni-from-scratch/blob/main/appendix/A_pytorch_primer/exercises/exercises.ipynb) · [Open them in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/truongpx396/Omni-from-scratch/blob/main/appendix/A_pytorch_primer/exercises/exercises.ipynb)

Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.

1. **Warm-up:** count a module's parameters by hand, then check with PyTorch.
2. **Core:** train a module to learn y = 3x − 1, and read the learned weights.

## Further reading

- [Courses and books](../../docs/resources.md#1-courses-books-playbooks): Appendix A of *Build a
  Large Language Model (From Scratch)* covers PyTorch in more depth.
- [Glossary](../../docs/glossary.md): every term used here.

## Feedback

How clear was this appendix? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
your time, and how often you re-read. Name the appendix in the form; your answers shape the
next release.

[feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
