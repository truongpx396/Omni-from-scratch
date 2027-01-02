# Hardware and cost

This page says what each track needs and roughly what it costs, how to estimate a run before you
start it, and how to read the numbers. [Appendix E](appendix/E_hardware_cost.md) works through the
capstone budgets step by step.

## Reference hardware

| Name in configs | Device | Memory | Peak speed (trillion operations per second) | Approximate price |
|---|---|---|---|---|
| `laptop-cpu` | a modern laptop, no GPU | 16 GB RAM | 0.5 | free |
| `t4-16gb` | the free GPU on Colab and Kaggle | 16 GB | 65 (fp16, with `precision.dtype=auto`; 8.1 in fp32) | free, with weekly limits ([cloud notebooks](https://github.com/truongpx396/Omni-from-scratch/blob/main/setup/cloud-notebooks.md)) |
| `rtx4090-24gb` | consumer GPU | 24 GB | 165 (bf16) | about US$0.40 per hour rented |
| `a10g-24gb` | cloud GPU | 24 GB | 125 (bf16) | about US$1.00 per hour |
| `l4-24gb` | cloud GPU | 24 GB | 121 (bf16) | about US$0.80 per hour |
| `a100-80gb` | data-center GPU | 80 GB | 312 (bf16) | about US$1.80 per hour |
| `h100-80gb` | data-center GPU | 80 GB | 989 (bf16) | about US$2.50 per hour |

The same table lives in `omni/core/estimate.py`; update both together. "Peak speed" is the
maker's dense number; real training reaches 30% to 45% of it, which the estimates assume. That
share is called the **utilization**; `omni plan --mfu` sets it.

### How the prices were set

Prices are rough on-demand rental prices per GPU-hour, read in December 2026 from the public price
pages of several cloud and GPU-rental providers, rounded to a typical value. They change often, and
spot or reserved prices are lower. Check today's price before a long run, and pass your own with
`omni plan --usd`.

## Which GPU for a full run

Every chapter's full-run hours in `chapter.toml` are for one GeForce 4090 (`rtx4090-24gb`). Each
chapter's **At a glance** table, and the [roadmap](roadmap.md), turn them into times on other GPUs
with the speeds above (peak speed times utilization):

| GPU | Time, compared with a 4090 | A 3-hour run |
|---|---|---|
| L4 or A10G (rented, 24 GB) | about 1.3 to 1.4 times as long | about 4 hours, US$3 to US$4 |
| T4 (free on Colab and Kaggle, 16 GB, fp16) | about 6 times as long | about 19 hours, over two or more sessions |
| A100 (rented, 80 GB) | about half | about 1.5 hours |

The T4's utilization was measured on the Chapter 05 and 06 models. The other GPUs use the assumed
utilization, so treat their times as plans. A free T4 is enough for the shorter full runs. Kaggle
gives about 30 GPU hours a week, so a run that needs more than that is quicker and simpler on a
rented GPU. Full configs may need more than a T4's 16 GB: halve the batch and accumulate gradients
(Chapter 08).

## Capstone budgets

| Tier | Hardware | Time limit | Cost limit |
|---|---|---|---|
| Smoke | laptop | under 30 minutes | free |
| Baseline | one 24 GB GPU | 24 hours | US$50 |
| Pro | one node with 8 H100 GPUs | 8 hours | US$300 |

A run passes its tier if it meets the time limit or the cost limit.

## Estimate before you run

Every `omni train` run prints an estimate at the start: minutes, memory and dollars. `omni plan`
goes the other way: from a budget to a model size and a number of training tokens, using
Chapter 09's compute-optimal rule (about 20 tokens per parameter).

```bash
omni plan --gpu rtx4090-24gb --hours 24      # what fits in a day on one 24 GB GPU
omni plan --gpu h100-80gb --usd 300          # what US$300 of one H100 buys
```

Training compute is about 6 × parameters × tokens floating-point operations. Divide by the peak
speed times the utilization to get seconds. Memory for weights, gradients and AdamW state is about 16
bytes per parameter in mixed precision, before activations.

## Several GPUs

`omni plan` budgets one device. For N GPUs, multiply the hours by N and by the **scaling
efficiency**: throughput on N GPUs over N times one GPU's. Chapter 10 measures it; on one machine,
data parallelism usually reaches 85% to 95%.
