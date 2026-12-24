# Troubleshooting

Start with the pitfalls table in the chapter you are reading. If that does not help, use this page.

## The loss explodes or turns into "nan"

Check these in order. Change one thing, then run again.

1. **Learning rate.** Halve it. A rate that is too high is the most common cause.
2. **Precision.** If you use 16-bit numbers, switch to 32-bit for one run. If the problem goes away,
   add gradient clipping or keep some layers in 32-bit.
3. **Normalization.** Check that every block normalizes its input, and that attention divides by the
   square root of the head size.
4. **Data.** Look at a few real batches. Empty documents, repeated text, or broken labels can all
   cause spikes.
5. **Compare.** Plot your loss next to the reference log in the chapter's `expected/` folder. Note
   the step where the two curves part.

## Out of memory (OOM)

When memory runs out, the `omni` tool prints this list. Try the fixes in order until the run fits:

1. Use a **smaller batch** (`train.batch_tokens` or `train.batch_size`).
2. Add **gradient accumulation** (`train.grad_accum = 2`, then 4, then 8). The effective batch stays
   the same.
3. Turn on **gradient checkpointing** (`train.grad_checkpointing = true`). It trades time for memory.
4. Use **lower precision** (`precision.dtype = "bf16"`).
5. Use a **smaller model** (`model.d_model` or `model.n_layers`).

## Apple computers

On a Mac, PyTorch runs on the GPU through Metal Performance Shaders (MPS).

- Some operations are slower than on other GPUs, and a few fall back to the CPU.
- `torch.compile` is turned off on MPS. The code runs normally without it.
- Results can differ from other GPUs in the last digits. Chapters give expected values as ranges for this
  reason.

## Windows

- `torch.compile` is turned off on Windows, so runs are a little slower.
- Run commands from the repository folder, so relative paths like `configs/smoke.toml` work.
- If text looks garbled in the terminal, set `PYTHONUTF8=1` before running.

## Still stuck?

Open a question in the project's GitHub Discussions. Include the chapter number, the command you
ran, the full error, and the output of `omni doctor`.
