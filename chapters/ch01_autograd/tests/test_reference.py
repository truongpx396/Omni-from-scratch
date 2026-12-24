"""Reference tests: our scalar autograd must match PyTorch's autograd."""

import random

import pytest
import torch

from omni.autograd.nn import MLP
from omni.autograd.value import Value


def random_expression(rng: random.Random):
    """Build the same random expression twice: with Value and with float64 torch tensors."""
    leaves = [rng.uniform(0.5, 2.0) for _ in range(3)]
    ours = [Value(x) for x in leaves]
    ref = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in leaves]
    nodes_o, nodes_r = list(ours), list(ref)
    for _ in range(6):
        op = rng.choice(["add", "mul", "pow", "tanh", "exp", "relu", "sub", "div"])
        i, j = rng.randrange(len(nodes_o)), rng.randrange(len(nodes_o))
        a, b, ra, rb = nodes_o[i], nodes_o[j], nodes_r[i], nodes_r[j]
        if op == "add":
            o, r = a + b, ra + rb
        elif op == "mul":
            o, r = a * b, ra * rb
        elif op == "sub":
            o, r = a - b, ra - rb
        elif op == "div":
            o, r = a / (b * b + 1), ra / (rb * rb + 1)
        elif op == "pow":
            o, r = (a * a + 1) ** 0.5, (ra * ra + 1) ** 0.5
        elif op == "tanh":
            o, r = a.tanh(), ra.tanh()
        elif op == "exp":
            o, r = a.tanh().exp(), ra.tanh().exp()
        else:
            o, r = (a - 1).relu(), (ra - 1).relu()
        nodes_o.append(o)
        nodes_r.append(r)
    out_o = nodes_o[-1] + nodes_o[-2] * 2
    out_r = nodes_r[-1] + nodes_r[-2] * 2
    return ours, ref, out_o, out_r


@pytest.mark.parametrize("seed", range(50))
def test_random_expression_gradients_match_torch(seed):
    ours, ref, out_o, out_r = random_expression(random.Random(seed))
    out_o.backward()
    out_r.backward()
    assert out_o.data == pytest.approx(out_r.item(), abs=1e-9)
    for v, t in zip(ours, ref, strict=True):
        expected = 0.0 if t.grad is None else t.grad.item()
        assert v.grad == pytest.approx(expected, abs=1e-6)


def test_hand_example():
    """f = a*b + c at a=2, b=-3, c=10: f=4, df/da=-3, df/db=2, df/dc=1 (section 2)."""
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    f = a * b + c
    f.backward()
    assert (f.data, a.grad, b.grad, c.grad) == (4.0, -3.0, 2.0, 1.0)


def test_node_used_twice_accumulates_gradient():
    a = Value(3.0)
    b = a + a
    b.backward()
    assert a.grad == 2.0


def test_mlp_gradients_match_torch():
    """The tiny Value MLP gives the same loss and gradients as the same torch MLP."""
    random.seed(0)
    mlp = MLP(3, [4, 4, 1])
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0]]
    ys = [1.0, -1.0, -1.0]
    loss = sum(((mlp(x) - y) ** 2 for x, y in zip(xs, ys, strict=True)), Value(0.0))
    loss.backward()

    layers = []
    for layer in mlp.layers:
        lin = torch.nn.Linear(len(layer.neurons[0].w), len(layer.neurons), dtype=torch.float64)
        with torch.no_grad():
            lin.weight.copy_(torch.tensor([[w.data for w in n.w] for n in layer.neurons], dtype=torch.float64))
            lin.bias.copy_(torch.tensor([n.b.data for n in layer.neurons], dtype=torch.float64))
        layers.append(lin)
    h = torch.tensor(xs, dtype=torch.float64)
    for k, lin in enumerate(layers):
        h = lin(h)
        if k < len(layers) - 1:
            h = torch.tanh(h)
    ref_loss = ((h.squeeze(-1) - torch.tensor(ys, dtype=torch.float64)) ** 2).sum()
    ref_loss.backward()

    assert loss.data == pytest.approx(ref_loss.item(), abs=1e-9)
    for layer, lin in zip(mlp.layers, layers, strict=True):
        for n_idx, neuron in enumerate(layer.neurons):
            for w_idx, w in enumerate(neuron.w):
                assert w.grad == pytest.approx(lin.weight.grad[n_idx, w_idx].item(), abs=1e-6)
            assert neuron.b.grad == pytest.approx(lin.bias.grad[n_idx].item(), abs=1e-6)
