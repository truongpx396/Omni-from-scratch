# How to use this curriculum

This page explains who the curriculum is for, how to pick a track, and how each chapter works.

## Who it is for

- **Beginners** know Python but little deep learning. Read every chapter in order.
- **Practitioners** know PyTorch basics. Skim Part I, then jump to Part III.
- **Researchers** want a clean baseline to change. Start with Chapter 24, the speedrun.
- **Contributors** want to add or fix a chapter. Start with the chapter template in `templates/chapter/`.

## Pick a track

A track is a path through the chapters that fits your hardware.

| Track | Hardware | What you run |
|---|---|---|
| Laptop | 16 GB RAM, no GPU | every chapter's smoke run |
| Single-GPU | one 24 GB GPU | every full run, and the baseline capstone |
| Scale-up | up to one node with 8 H100 GPUs | distributed chapters, and the pro capstone |
| Practitioner fast path | any | only the chapters marked "required" for practitioners |

Each chapter lists its tracks in its `chapter.toml` file. The [roadmap](roadmap.md) shows them
all at once. Run `omni doctor` to get a recommendation for your machine.

## How a chapter works

Every chapter has the same parts, in the same order:

1. **In one sentence** and an **everyday analogy**. You get the idea before any detail.
2. **What you will build**: a small diagram.
3. **At a glance**: goals, what you need, your time, and where the notebook runs. It also gives the
   optional full run's time on a rented 24 GB GPU and on a free T4.
4. **Concept sections**. Each one goes from intuition, to a tiny example you can check by hand,
   to minimal code, to a test, to the faster version, to a measured comparison.
5. **Good practices and common pitfalls**: symptom, cause and fix.
6. **Scale-up path**: what changes when the model is 10 or 100 times bigger.
7. **Recap**: five bullets.
8. **Exercises**, **further reading**, and a one-minute **feedback** form.

You can read a chapter in three ways. They always match, because one source file produces all of them:

- `main.ipynb`, the notebook, to run cell by cell;
- `README.md`, the page you read on GitHub or on the docs site;
- `summary.py`, the whole chapter as one script. Run it with
  `python summary.py --config configs/smoke.toml`.

## Reading "Expected output" blocks

After every runnable step you see an **Expected output** block. Compare it with your output.

- Hand-checked numbers and pass/fail lines must match exactly.
- Random results (like a spread of values) should match within the stated range.
- Timings depend on your machine. Only the rough size should match.
- The outputs were recorded on a laptop CPU. On a GPU, losses and scores differ slightly: GPU math
  adds numbers in a different order. Set `OMNI_DEVICE=cpu` to reproduce the CPU numbers.

If your output is far off, check the pitfalls table first. Then see [troubleshooting](troubleshooting.md).

## Long runs: stop and continue

Full runs take hours, and a laptop sleeps or a free cloud session ends. Every long job in the
course can stop at any moment and continue later. Run the same command again:

| Job | How to continue | What is kept |
|---|---|---|
| Training (`omni train ...`) | add `--resume auto` | checkpoints at each evaluation, and every `train.save_every` steps; the tokenizer and token shards |
| A chapter's training script (`summary.py`, Chapters 05, 06 and 11–21) | add `--resume auto` | the same as `omni train` |
| Scaling sweep (Chapter 09 `summary.py`) | the same command | every finished point; each point's own checkpoints |
| Benchmark (`omni bench`) | the same command | every finished row |
| Cleaning (`omni data clean`) | the same command | every finished step (filters, exact copies, near copies, test leaks) |
| Download (`omni data fineweb-sample`, `omni fetch`) | the same command | finished files, and partly downloaded artifacts |

Saved work is reused only if its settings match. Change a setting, and that part runs again. To
start over on purpose, delete the run folder or pass `--fresh` where a command offers it.
Checkpoints are written to a temporary folder first and swapped in, so a run killed while saving
keeps its previous checkpoint.

Long test runs can continue too. `uv run pytest --sw` stops at the first failure, and the next
`--sw` run starts from that test. `uv run pytest --lf` reruns only the tests that failed last time.

## Starting in the middle

You do not have to read every chapter. Each chapter lists the checkpoints it needs in
`boundary_in`. Download them with `omni fetch <id>`, then start right away.

## Getting help

- Check the chapter's pitfalls table and the [troubleshooting](troubleshooting.md) page.
- Search the project's GitHub Discussions, or ask a new question there.
- Found a mistake in a chapter? Open an issue with the chapter number and what you saw.
