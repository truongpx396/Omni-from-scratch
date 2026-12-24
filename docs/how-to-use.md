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
3. **At a glance**: goals, what you need, reading time, and compute time.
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

If your output is far off, check the pitfalls table first. Then see [troubleshooting](troubleshooting.md).

## Starting in the middle

You do not have to read every chapter. Each chapter lists the checkpoints it needs in
`boundary_in`. Download them with `omni fetch <id>`, then start right away.

## Getting help

- Check the chapter's pitfalls table and the [troubleshooting](troubleshooting.md) page.
- Search the project's GitHub Discussions, or ask a new question there.
- Found a mistake in a chapter? Open an issue with the chapter number and what you saw.
