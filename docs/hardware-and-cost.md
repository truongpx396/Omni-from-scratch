# Hardware and cost

This page says what each track needs and roughly what it costs. Chapter 09 and appendix E will
expand it with worked examples.

## Reference hardware

| Name in configs | Device | Memory | Approximate price |
|---|---|---|---|
| `laptop-cpu` | a modern laptop, no GPU | 16 GB RAM | free |
| `t4-16gb` | the free GPU on Colab and Kaggle | 16 GB | free, with weekly limits ([cloud notebooks](https://github.com/truongpx396/Omni-from-scratch/blob/main/setup/cloud-notebooks.md)) |
| `rtx4090-24gb` | consumer GPU | 24 GB | about US$0.40 per hour rented |
| `a10g-24gb` | cloud GPU | 24 GB | about US$1.00 per hour |
| `l4-24gb` | cloud GPU | 24 GB | about US$0.80 per hour |
| `a100-80gb` | data-center GPU | 80 GB | about US$1.80 per hour |
| `h100-80gb` | data-center GPU | 80 GB | about US$2.50 per hour |

Prices are rough on-demand prices from December 2026. They change often. The same table lives in
`omni/core/estimate.py`, so update both together.

## Capstone budgets

| Tier | Hardware | Time limit | Cost limit |
|---|---|---|---|
| Smoke | laptop | under 30 minutes | free |
| Baseline | one 24 GB GPU | 24 hours | US$50 |
| Pro | one node with 8 H100 GPUs | 8 hours | US$300 |

A run passes its tier if it meets the time limit or the cost limit.

## Estimate before you run

Every `omni train` run prints an estimate at the start. It shows the minutes, memory and dollars it
expects. Chapter 09 adds `omni plan`, which turns a budget into a model size and a token count.
