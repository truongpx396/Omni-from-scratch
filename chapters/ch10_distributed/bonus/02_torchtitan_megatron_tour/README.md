# Bonus 02: a tour of torchtitan and Megatron-LM (optional)

The chapter's parallel layers are minimal on purpose. Two reference stacks show the full versions:

- **torchtitan** (PyTorch): FSDP2, tensor, pipeline, context and expert parallelism composed on a
  multi-dimensional `DeviceMesh`, with float8 and `torch.compile`. Read how a model is parallelized
  in one function per strategy, and how the mesh names its dimensions (`dp_shard`, `tp`, `pp`,
  `cp`, `ep`).
- **Megatron-LM** (NVIDIA): the original column/row-parallel layers, sequence parallelism (sharding
  the activations between the tensor-parallel all-reduces), interleaved pipeline schedules that
  shrink the bubble, and fused kernels.

Exercise: find, in each code base, the equivalents of our `CopyToRanks`, `SumAcrossRanks`,
`one_f_one_b` and `ring_attention`, and list what each adds (overlap, memory savings, fused
kernels). Expert parallelism with a backward pass needs a differentiable all-to-all; see how
torchtitan implements it, which our `parallel.strategy = "fsdp+ep"` does not do yet.
