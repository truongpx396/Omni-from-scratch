# Bonus 02: running on a laptop (optional)

On a laptop, decoding is limited by memory bandwidth: each token reads every weight once. So the
fastest model is the smallest one in bytes.

1. **Pick the device:** PyTorch's `mps` device uses an Apple Silicon GPU; elsewhere use the CPU with
   `torch.set_num_threads` set to the number of performance cores.
2. **Shrink the weights:** int8 halves bf16; int4 quarters it. The chapter's `QuantLinear` rebuilds
   floats in Python, which is slow; llama.cpp's GGUF format and its kernels unpack inside the
   matrix product. Convert a model with llama.cpp's conversion script and compare tokens per second.
3. **Keep the cache small:** use grouped-query or latent attention (Chapter 06), and the eviction
   policy of exercise ch23.e2 for long conversations.

Measure first-token time and tokens per second for each step on your own laptop, and record the
numbers next to the model size.
