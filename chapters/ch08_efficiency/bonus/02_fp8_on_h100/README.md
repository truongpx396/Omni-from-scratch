# Bonus 02: fp8 training on an H100 (optional, third-party kernels)

H100 and newer GPUs multiply 8-bit floating-point numbers (fp8) twice as fast as bf16. fp8 has
very few digits and a small range, so each tensor needs its own **scale**: multiply it into range
before the cast, and divide it out after the multiply.

The chapter's loop does not do this itself. This bonus uses a third-party path, clearly labeled:

- **torchao** (`torchao.float8.convert_to_float8_training(model)`) swaps linear layers for fp8
  versions with automatic scaling. It is maintained by the PyTorch team.
- **Transformer Engine** from NVIDIA does the same with its own layers.

Try it on `configs/full.toml` with the modern model:

1. Train 300 steps in bf16, then 300 steps with fp8 linear layers. Same seed.
2. Compare tokens per second and validation loss.
3. Keep the first and last layers and the output head in bf16; they are the most sensitive.

Expect about 1.3 to 1.6 times the bf16 speed on large matrices, and almost no gain on small ones.
