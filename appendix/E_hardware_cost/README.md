# Appendix E: Hardware and cost, worked examples

[docs/hardware-and-cost.md](../../docs/hardware-and-cost.md) has the reference hardware, prices and
rules. This appendix applies them to the capstone's tiers, with `omni plan` doing the arithmetic.

## The three numbers that decide a run

1. **Compute:** training costs about 6 × parameters × tokens floating-point operations (FLOPs).
2. **Speed:** a GPU delivers its peak speed times its utilization, about 35% to
   40% for a well-tuned small run.
3. **Memory:** weights, gradients and AdamW state take about 16 bytes per parameter in mixed
   precision. Activations come on top and shrink with smaller batches or activation checkpointing.

## Example 1: the baseline tier (one 24 GB GPU, 24 hours)

```text
$ omni plan --gpu rtx4090-24gb --hours 24
time, cost    24.0 h, $9.60
compute       4.99e+18 FLOPs
model         204M parameters (16 layers x d_model 1024)
data          4.08B tokens
memory        about 3.3 GB for weights, gradients and AdamW
```

A day on a rented 24 GB consumer GPU costs about US$10, well under the US$50 limit. It trains a
model of about 200 million parameters on 4 billion tokens. The capstone spends that budget on the
Thinker and shares it with the encoders' alignment, the Talker and post-training; Chapter 24
splits it by stage.

## Example 2: the pro tier (8 H100 GPUs, 8 hours)

8 GPUs for 8 hours are 64 GPU-hours. With a scaling efficiency of 90% (Chapter 10), that is the
work of 57.6 hours on one GPU:

```text
$ omni plan --gpu h100-80gb --hours 57.6
time, cost    57.6 h, $144.00
compute       8.20e+19 FLOPs
model         827M parameters (26 layers x d_model 1600)
data          16.54B tokens
```

The rental bill is the full 64 GPU-hours, about US$160, inside the US$300 limit. Sixteen times the
baseline's compute buys a model about four times larger, trained on four times more tokens: the
compute-optimal rule grows both together.

## Example 3: free cloud notebooks

```text
$ omni plan --gpu t4-16gb --hours 12
model         30M parameters (8 layers x d_model 576)
data          0.59B tokens
```

Twelve hours across a few free sessions train a 30-million-parameter model: enough for every
chapter's full run except the capstone's larger tiers. Save often and resume (`--resume auto`),
because free sessions stop without warning.

## Checklist before paying for a run

- Run the smoke config first, on the same code, and read the printed estimate.
- Measure your real speed with `omni bench` for a few minutes; replace the default utilization with it
  (`omni plan --mfu`).
- Turn on `train.save_every` so a stopped machine loses minutes, not hours.
- Write down the price per hour and the date: the report card records the cost.
