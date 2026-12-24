# Appendix D: Troubleshooting by chapter

Start with the general guide, [docs/troubleshooting.md](../../docs/troubleshooting.md). It covers
exploding losses, memory errors, Macs and Windows. This page adds questions people ask about each
chapter.

## Chapter 00: Setup

- **"`omni: command not found`."** The project environment is not active. Prefix commands with
  `uv run`, for example `uv run omni doctor`.
- **"The doctor recommends the laptop track, but I have a GPU."** The single-GPU track needs about
  20 GB of GPU memory. Smaller GPUs still speed up smoke runs.

## Chapter 01: Autograd

- **"My gradient is twice too large."** A value used twice gets gradient from both uses. Use `+=`
  in every `_backward`, and zero the gradients before each backward pass.
- **"The starting loss is much higher than ln C."** The last layer's outputs start too large.
  Shrink its weights, as section 10 shows.

## Chapter 02: Tokenization

- **"Decoded text shows � characters."** You decoded tokens one at a time, and a token held part
  of a multi-byte character. Decode the whole list at once.
- **"Training is slow."** Use `train_bpe`, the incremental version. The naive one is for reading.
- **"My vocabulary is smaller than I asked for."** The text ran out of pairs to merge. Use more
  text, or a smaller vocabulary.

## Chapter 03: Attention

- **"My output has nan values."** A row has every score masked. Make sure each token can see at
  least itself.
- **"PyTorch's attention disagrees with mine."** Check the mask meaning. In `nn.MultiheadAttention`,
  True means blocked.

## Chapter 04: GPT

- **"The downloaded weights produce garbage."** OpenAI's checkpoints store their linear layers
  transposed. Transpose `c_attn`, `c_proj` and `c_fc`.
- **"Generation crashes on long text."** The model only knows `seq_len` positions. Crop the context
  to the last `seq_len` tokens.

## Chapter 05: Pretraining

- **"The loss drops, then jumps to nan."** The learning rate is too high, or there is no warmup.
  Halve the rate, and keep a warmup of a few hundred steps.
- **"The validation loss rises while the training loss falls."** The model memorizes its text. Use
  more data, or stop earlier.
- **"`omni chat` says the folder has no tokenizer.json."** Point `--ckpt` at the checkpoint folder,
  for example `runs/ch05-smoke/checkpoints/last`.
