# GENERATED from chapters/ch01_autograd/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch01_autograd (see its README for the explanation)."""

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
