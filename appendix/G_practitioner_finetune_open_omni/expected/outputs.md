# Appendix G: expected outputs

Recorded on 2026-12-26 with transformers 5.27, peft 0.22 and trl 1.20 on an Apple Silicon laptop
CPU, with `hf-internal-testing/tiny-random-LlamaForCausalLM`.

- **Exact:** the data format and the parameter counts.
- **Close:** the losses and the accuracies.
- **Noisy:** times.

## Smoke run (600 steps, LoRA rank 16 on all linear layers plus a trainable output layer)

```text
trainable params: 523,776 || all params: 1,556,048 || trainable%: 33.66   (mostly the output layer)
trained in 25 s; loss 1.35; exact answers 0% -> 13%   (30 held-out instructions)
```

The printed loss is the average over the run: it falls from about 10.4 to about 0.9, and the token
accuracy reaches about 70%.

LoRA alone (no trainable output layer) barely moves this model: the loss stays near ln 32,000 ≈
10.4. Its layers are 16 wide, too narrow to steer a 32,000-word output layer through low-rank
changes. Twice as many steps stay near 13% exact.

## Full run

Pending (see `PENDING`): Qwen2.5-Omni-7B's Thinker on spoken instructions.
