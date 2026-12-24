# Chapter 03: expected outputs

Recorded on 2026-12-24 with Python 3.12 and PyTorch 2.16.0 on an Apple Silicon laptop CPU.
Exact values: hand example, mask, pass/fail lines, grid sizes. Close values: spreads (±0.1) and
differences (< 1e-5). Machine-dependent: timings.

```text
scores:
 tensor([[1., 0., 1.],
        [0., 1., 1.],
        [1., 1., 2.]])
weights:
 tensor([[0.4223, 0.1554, 0.4223],
        [0.1554, 0.4223, 0.4223],
        [0.2119, 0.2119, 0.5761]])
output:
 tensor([[0.8446, 0.5777],
        [0.5777, 0.8446],
        [0.7881, 0.7881]])
torch.Size([1, 5, 4])
d=    4   spread before:   1.96   after dividing by sqrt(d): 0.98
d=   64   spread before:   8.46   after dividing by sqrt(d): 1.06
d= 1024   spread before:  31.69   after dividing by sqrt(d): 0.99
tensor([[1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1]], dtype=torch.int32)
first 4 outputs unchanged: True
last output changed:       True
torch.Size([1, 5, 8])
largest difference, looped vs batched: 1.8e-07
max difference vs PyTorch: 1.2e-07
same answer: True
naive: 2.8 ms   fused: 1.3 ms   speed-up: 2.1x
  1,024 tokens -> score grid of     0.03 GB
  8,192 tokens -> score grid of     2.15 GB
 32,768 tokens -> score grid of    34.36 GB
131,072 tokens -> score grid of   549.76 GB
max difference vs PyTorch: 1.2e-07
first 9 outputs unchanged: True
```

`python summary.py --config configs/smoke.toml` prints the last two lines.

Full chapter run time: about 1.4 s. Tests: 17 passed in 2.7 s.
