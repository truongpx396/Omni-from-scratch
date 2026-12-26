## What this changes

<!-- One or two sentences. Link the task ids (for example T157) or the issue. -->

## Definition of Done

- [ ] Anatomy parts present; `uv run python tools/check_chapters.py` passes (includes readability)
- [ ] Reference, overfit and smoke tests pass (`uv run pytest -m "not gpu and not multigpu and not net and not slow"`)
- [ ] Generated files match the source (`uv run python tools/build_chapters.py --check`)
- [ ] Expected outputs, pitfalls table, scale-up path and ≥ 3 references present
- [ ] Full-run reference log published, or `expected/PENDING` names an owner
- [ ] `CHANGELOG.md` updated and `last_verified` set

## Constitution check (Principles I–VII)

- [ ] **I. Learner-first clarity:** short sentences, terms defined, an analogy and a recap
- [ ] **II. Honest from-scratch:** built by hand, or a registered reused component with a from-scratch alternative
- [ ] **III. Runs small, scales clearly:** a laptop smoke run, plus a clear path to the full run
- [ ] **IV. Test against a reference:** new parts are checked against hand values or a reference
- [ ] **V. Measure, then optimize:** numbers come from measurements, with hardware and date
- [ ] **VI. Reproducible by default:** seeds, configs and pinned versions; results in `expected/`
- [ ] **VII. Simple, hackable, single-source:** `main.py` is the only edited source; module ownership respected

## Measurements

<!-- What you ran, on what hardware, and what it printed. -->
