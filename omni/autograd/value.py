# GENERATED from chapters/ch01_autograd/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch01_autograd (see its README for the explanation)."""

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
