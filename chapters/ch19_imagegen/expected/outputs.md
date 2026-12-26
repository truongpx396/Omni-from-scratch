# ch19: expected outputs

Recorded on 2026-12-26 with PyTorch 2.16.0 on an Apple Silicon laptop CPU (shared with other work,
so times are high).

- **Exact:** the scene, the faithfulness of real and blank images, and the parameter counts.
- **Close (±5 points):** the toy flow, faithfulness of the flow head.
- **Noisy (±15 points):** faithfulness of the code model, which depends on Chapter 16's VQ
  tokenizer; times.

## The task and its score

```text
a red square at the bottom right and a yellow square at the top left (64, 64, 3)
real scenes: 100%; a blank image: 52%
```

A blank image already passes about half the checks (it shows no wrong colour), so 52% is the floor.

## The tiny VAE (600 steps) and a 2-D toy flow

```text
trained in 16 s; reconstruction loss 0.0013
loss 1.935; 96% of samples within 0.5 of a corner
```

## The flow head on a language model (3,000 steps, 64 held-out captions)

```text
guidance 1.0: faithfulness 100%
guidance 3.0: faithfulness 100%
trained in 457 s
```

## The other way: image codes, one at a time (1,000 steps)

With Chapter 16's VQ tokenizer trained for its full 400 steps (`runs/ch16-vq-smoke`):

```text
trained in 229 s; faithfulness 85%
```

## Quality per FLOP

```text
flow head + VAE         1.3M parameters, 6.4e+13 training FLOPs,  457 s: faithfulness 100%
codes, one at a time    0.8M parameters, 2.2e+13 training FLOPs,  229 s: faithfulness 85%
```

## `python summary.py --config configs/smoke.toml train.max_steps=1500`

```text
faithfulness: guidance 1.0 100%, guidance 3 100% (a blank image: about 50%)
```

Two runs that went wrong, kept as lessons:

- With a LayerNorm and GELU backbone instead of RMSNorm and SwiGLU, the same 1,500 steps score
  39%, below a blank image: the samples ignore the caption.
- At 500 steps the VAE gets only 100 steps, and faithfulness stays near 32%.

## Full run

Pending (see `PENDING`): the flow head on Chapter 06's full model.
