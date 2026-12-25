# Bonus 01: a fused RMSNorm kernel in Triton (optional, needs a GPU)

`torch.compile` writes fused kernels for you. Writing one by hand shows what it does. Triton lets
you write a GPU kernel in Python-like code.

RMSNorm reads each row, computes its root mean square, and scales the row. Plain PyTorch does this
in several passes over memory. A fused kernel reads each row once and writes it once:

```python
import triton
import triton.language as tl

@triton.jit
def rmsnorm_kernel(x_ptr, w_ptr, out_ptr, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    rms = tl.sqrt(tl.sum(x * x, axis=0) / n_cols + eps)
    w = tl.load(w_ptr + cols, mask=mask)
    tl.store(out_ptr + row * n_cols + cols, x / rms * w, mask=mask)
```

Launch it with one program per row: `rmsnorm_kernel[(rows,)](x, w, out, cols, 1e-6, BLOCK=...)`,
where BLOCK is the next power of two above the row length. Then:

1. Check it against `omni.nn.modern.rmsnorm.RMSNorm` (to about 1e-3 in bf16).
2. Time both with `omni.bench.harness.time_steps(..., device="cuda")`.
3. Compare with `torch.compile(RMSNorm(...))`. The compiler often matches the hand-written kernel.

These cells need a CUDA GPU; Triton does not run on a laptop CPU.
