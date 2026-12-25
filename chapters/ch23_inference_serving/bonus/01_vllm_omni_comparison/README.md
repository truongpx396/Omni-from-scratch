# Bonus 01: compare with vLLM and vLLM-Omni (optional, practitioner path)

The chapter's engine shows the ideas; production engines add three big ones:

- **Continuous batching:** a finished request leaves the batch at once and a waiting one joins, so
  no row idles until the longest answer ends.
- **Paged key-value memory (PagedAttention):** the cache is stored in fixed-size blocks, like
  virtual memory, so requests of different lengths share memory without waste.
- **Fused kernels:** attention and quantized matrix products run as single GPU kernels.

Try it on a small open model:

1. `pip install vllm` on a Linux machine with an NVIDIA GPU, and serve a small model with
   `vllm serve <model>`. Measure tokens per second at batch sizes 1, 8 and 64 with its benchmark
   script, and compare with `Batcher` on the same GPU.
2. vLLM-Omni serves Thinker–Talker models such as Qwen2.5-Omni with streaming speech. Measure its
   first-audio latency against the chapter's `stream_turn`.

Write down where the gap comes from. Usually most of it is kernels and memory layout, not the
algorithm you already know.
