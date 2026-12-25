# Bonus 03: where the memory goes (optional)

Training memory has four parts. With N parameters and AdamW in fp32:

| Part | Bytes | 100M parameters |
|---|---|---|
| Weights | 4 N | 0.4 GB |
| Gradients | 4 N | 0.4 GB |
| AdamW moments (two per weight) | 8 N | 0.8 GB |
| Activations | grows with batch × length × width × layers | often the largest |

So the fixed part is 16 bytes per parameter. Activations are what batch size, sequence length,
gradient checkpointing and bf16 change.

Measure it yourself on a GPU:

1. `torch.cuda.reset_peak_memory_stats()`, run one training step, then read
   `torch.cuda.max_memory_allocated()`.
2. Double the batch size and measure again. The increase is the activation memory of one batch.
3. Turn on `train.grad_checkpointing` and measure again. Most of the activations should be gone.
4. Compare with `omni.core.estimate.estimate(cfg)["memory_gb"]`. How close is the rule of thumb?

`torch.cuda.memory._record_memory_history()` plus the viewer at pytorch.org/memory_viz shows every
allocation on a timeline.
