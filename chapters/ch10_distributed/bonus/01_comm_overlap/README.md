# Bonus 01: overlapping communication with computation (optional)

Our data-parallel hook all-reduces each gradient as soon as it is ready, but it waits for each
all-reduce to finish. Real implementations overlap more:

1. **Asynchronous collectives:** `dist.all_reduce(grad, async_op=True)` returns a handle; keep the
   handles, and `wait()` for all of them just before the optimizer step.
2. **Buckets:** small gradients waste time on many tiny messages. PyTorch's DDP packs gradients
   into buckets of about 25 MB and reduces a bucket when all of its gradients are ready.
3. **FSDP prefetching:** FSDP2 all-gathers the next block's weights while the current block
   computes (`reshard_after_forward` and explicit prefetch).

Measure on 2 GPUs: step time with blocking all-reduces, with `async_op=True`, and with PyTorch's DDP.
Profile one step with `torch.profiler` (Chapter 08) and look for gaps between kernels: each gap is
communication that did not overlap.
