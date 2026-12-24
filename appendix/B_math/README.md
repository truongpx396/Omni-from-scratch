# Appendix B: Math refresher

Every idea below comes with a five-line PyTorch example. Run any of them in a Python shell after
`import torch`. You do not need more math than this to finish the curriculum.

## Vectors and matrices

A **vector** is a list of numbers, like a point in space. A **matrix** is a grid of numbers. A
neural network layer is mostly one matrix that turns one vector into another.

```python
v = torch.tensor([1.0, 2.0, 3.0])          # a vector with 3 numbers
M = torch.tensor([[1.0, 0.0, 0.0],
                  [0.0, 2.0, 0.0]])        # a 2 x 3 matrix
print(M @ v)                               # tensor([1., 4.]): 3 numbers in, 2 out
```

## Dot products

The **dot product** of two vectors multiplies them number by number, then adds everything up. It
is large when the vectors point the same way. Attention uses it to measure how well two words match.

```python
a = torch.tensor([1.0, 2.0])
b = torch.tensor([3.0, 4.0])
print(a @ b)                               # 1*3 + 2*4 = 11
print(a @ torch.tensor([-2.0, 1.0]))       # 0: these two point at right angles
```

## Softmax

**Softmax** turns any list of scores into probabilities: all positive, adding up to 1. Bigger
scores get bigger shares. It raises e to each score, then divides by the total.

```python
scores = torch.tensor([2.0, 1.0, 0.0])
probs = torch.softmax(scores, dim=0)
print(probs)                               # tensor([0.6652, 0.2447, 0.0900])
print(probs.sum())                         # tensor(1.)
```

## Log-likelihood and cross-entropy

A model gives the true answer some probability p. The loss is −ln p. It is 0 when the model is
sure and right, and large when it is sure and wrong. Averaged over many examples, this is the
**cross-entropy loss** that trains every language model.

```python
import math
print(-math.log(0.9))                      # 0.105: confident and right is cheap
print(-math.log(0.01))                     # 4.605: confident and wrong is expensive
logits = torch.tensor([[2.0, 1.0, 0.0]])
print(torch.nn.functional.cross_entropy(logits, torch.tensor([0])))  # -ln(0.6652) = 0.4076
```

## Gradients and the chain rule

The **gradient** of a result says how much it changes when each input changes a little. The
**chain rule** says: if y depends on u, and u depends on x, multiply the two rates. Backward passes
apply this rule from the output back to every weight.

```python
x = torch.tensor(2.0, requires_grad=True)
u = 3 * x                                  # du/dx = 3
y = u ** 2                                 # dy/du = 2u = 12
y.backward()
print(x.grad)                              # dy/dx = 12 * 3 = 36
```

## Probability basics

A **probability distribution** gives every possible outcome a chance, and the chances add up to 1.
**Sampling** picks one outcome at random, following those chances. Language models sample the next
token this way.

```python
torch.manual_seed(0)
probs = torch.tensor([0.7, 0.2, 0.1])
draws = torch.multinomial(probs, num_samples=1000, replacement=True)
print(torch.bincount(draws) / 1000)        # close to [0.7, 0.2, 0.1]
```

## The mean and the spread

The **mean** is the average. The **standard deviation** measures how spread out the numbers are
around it. Layer normalization (Chapter 04) shifts each vector to mean 0 and spread 1.

```python
x = torch.tensor([1.0, 2.0, 3.0])
print(x.mean())                            # 2.0
print(x.std(unbiased=False))               # 0.8165, the square root of 2/3
```
