<!--
Sync Impact Report (amendment 1.0.0 → 1.1.0, 2026-12-24)
- Version change: 1.0.0 → 1.1.0 (MINOR: Principle I materially expanded)
- Modified principles: I. Learner-First Clarity, which adds automated readability rules
  (one-sentence summary + analogy, 5-bullet recap, sentence-length limits, prose before code,
  abbreviations spelled out, hand-checkable examples) and names Chapter 03 as the pilot chapter
- Modified sections: Development Workflow & Quality Gates (DoD item 1 now includes readability)
- Templates: none modified
- Deferred TODOs: none

Previous report (template → 1.0.0):
- Version change: (unversioned template) → 1.0.0
- Principles defined (all new; template placeholders replaced):
  - [PRINCIPLE_1_NAME] → I. Learner-First Clarity
  - [PRINCIPLE_2_NAME] → II. Honest From-Scratch
  - [PRINCIPLE_3_NAME] → III. Runs Small, Scales Clearly
  - [PRINCIPLE_4_NAME] → IV. Test Against a Reference (NON-NEGOTIABLE)
  - [PRINCIPLE_5_NAME] → V. Measure, Then Optimize
  - Added → VI. Reproducible by Default
  - Added → VII. Simple, Hackable, Single-Source
- Added sections: Technical & Content Constraints; Development Workflow & Quality Gates
- Removed sections: none
- Templates: none modified (dependent templates read this file at runtime)
- Deferred TODOs: none
-->

# Omni-from-Scratch Constitution

## Core Principles

### I. Learner-First Clarity

Every piece of content exists to make a learner understand, not to impress.

- Each concept MUST follow the order: intuition (plain words + a diagram) → minimal code from
  scratch → test against a reference → efficient version → measured comparison.
- Every runnable step MUST show its expected output. Every chapter MUST state prerequisites,
  learning objectives, reading time, and compute time/cost up front.
- Text MUST use short, plain sentences. Each technical term MUST be defined when it first
  appears and listed in the glossary.
- Every chapter MUST include a "Good practices and common pitfalls" box (symptom → cause → fix)
  and a "Scale-up path" box.
- Readability is checked automatically, not only by review. Every chapter MUST:
  - open with an "In one sentence" summary (≤ 30 words) and an everyday analogy;
  - close with a 5-bullet "Recap";
  - keep prose at an average of ≤ 20 words per sentence, with none over 35;
  - put a plain-words prose cell before every code cell;
  - spell out every abbreviation on first use;
  - show each new idea on a tiny hand-checkable example before the general version.
- Chapter 03 is the pilot chapter. When in doubt about tone or depth, match it.

Rationale: the project's promise is "zero to pro". If a beginner cannot follow it, nothing else
counts. Measurable rules keep 25+ chapters equally clear.

### II. Honest From-Scratch

"From scratch" means the learner writes and understands the core.

- The core learning path MUST be hand-written in plain framework code (Python + PyTorch).
  High-level training or modeling libraries MAY appear only in clearly labeled comparison,
  bonus, or practitioner sections.
- The default capstone MUST train from scratch: the text tokenizer, the language backbone, the
  modality connectors, and the speech generator. Only the vision encoder, the audio encoder, and
  the speech codec MAY be reused pretrained components, and each MUST have a from-scratch
  chapter and an "all-from-scratch" config.
- Every reused component MUST be labeled as reused at the point of use, with its license.

Rationale: learners must be able to rebuild every part themselves. Shortcuts are allowed only
when they are visible and reversible.

### III. Runs Small, Scales Clearly

Every lesson MUST be runnable by someone with modest hardware.

- Every training stage MUST have a smoke config that completes in under 10 minutes on a laptop
  CPU, and a full config that states its reference hardware, time, memory, and cost.
- The capstone MUST support two tiers with the same code and recipe. Baseline: one 24 GB GPU,
  ≤ 24 h or ≤ US$50. Pro: one 8×H100 node, ≤ 8 h or ≤ US$300.
- Checkpoints and processed data MUST be downloadable at every chapter boundary, so any chapter
  can be started on its own.
- Non-NVIDIA and CPU-only fallbacks MUST work, with documented differences.

Rationale: access to compute should not decide who gets to learn. Small runs make fast feedback
loops possible.

### IV. Test Against a Reference (NON-NEGOTIABLE)

Every component MUST be proven correct before it is used or optimized.

- Each model component MUST have automated tests that compare it numerically against a
  reference implementation or known values (shapes, gradients, outputs within tolerance).
- Each training stage MUST have an "overfit one tiny batch" test and a smoke-run test.
- Each optimized or efficient variant MUST be tested for equivalence against its simple version.
- No chapter MAY merge with failing tests on any of the three supported desktop operating
  systems.

Rationale: in ML, silent bugs look like "it just trains worse". Reference tests are the only
reliable defense, and they teach the most important professional habit.

### V. Measure, Then Optimize

Efficiency claims MUST be backed by numbers the learner can reproduce.

- Every efficiency technique taught MUST ship with a benchmark reporting throughput, memory, and
  quality against the naive baseline on the learner's own hardware.
- Optimization MUST target a profiled bottleneck. Profiling MUST be shown before the fix.
- Reported results MUST be ranges over seeds or runs, not single best numbers.

Rationale: "highly efficient" is a core goal. Unmeasured speed-ups teach superstition, not
engineering.

### VI. Reproducible by Default

Anyone MUST be able to get the documented result from a clean checkout.

- All runs MUST use fixed seeds, a pinned environment, and a config file as the single source
  of hyperparameters (overridable from the command line).
- Every full run MUST publish a reference training log to compare curves against.
- Datasets MUST have dataset cards (source, size, license, alternative, bundled sample).
  Checkpoints MUST record the config and data version that produced them.
- The end-to-end omni speedrun MUST be a single command with a smoke variant, and MUST produce a
  report card (scores, latency, time, cost, hardware, config, seed).

Rationale: results that cannot be reproduced cannot be learned from, compared on a leaderboard,
or trusted.

### VII. Simple, Hackable, Single-Source

Code and content MUST stay small, readable, and consistent.

- Each chapter MUST have exactly one runnable chapter source. Its notebook, docs page, and
  summary script MUST be generated from it, and automation MUST fail on any drift.
- Every chapter MUST follow the standard chapter anatomy defined in the chapter template.
  Finished code MUST be promoted into the shared library rather than copy-pasted.
- Prefer flat, explicit code over abstraction: one concept per module, small explicit configs,
  no framework-within-a-framework. New abstraction MUST be justified by at least two real uses.
- New dependencies MUST be justified in the plan and pinned.

Rationale: learners read every line. Simplicity is the efficiency that matters most for
learning, and a single source keeps 25+ chapters consistent.

## Technical & Content Constraints

- **Stack:** Python with plain PyTorch for the core path. Any other tool MUST be justified in
  the plan's Constitution Check.
- **Hardware targets:** laptop (16 GB RAM, no GPU) for smoke runs; one 24 GB GPU for the
  Single-GPU track and baseline capstone; up to one 8×H100 node for the Scale-up track and pro
  capstone.
- **Data and licenses:** only openly licensed public data. Every bundled dataset, checkpoint,
  and third-party component MUST state its license. Gated data MUST have an open alternative.
- **Responsible use:** speech chapters MUST include responsible-use guidance and MUST NOT ship
  demos that clone real people's voices. Post-training MUST cover basic safety behavior.
- **Language:** curriculum text in plain English. The default capstone targets English, with a
  documented "add your own language" recipe.
- **Scope guard:** video generation and frontier-scale training are out of scope unless this
  constitution is amended.

## Development Workflow & Quality Gates

- **Spec-driven flow:** changes of chapter scale or larger follow specify → clarify → plan →
  tasks → implement. Every plan MUST include a Constitution Check against Principles I–VII.
- **Chapter Definition of Done**, all of which MUST hold before merge:
  1. All standard anatomy parts present and readability checks pass (verified automatically).
  2. Reference tests, overfit test, and smoke run pass on Linux, macOS, and Windows.
  3. Generated notebook, docs page, and summary script match the chapter source.
  4. Expected outputs, pitfalls box, scale-up box, and ≥ 3 curated references present.
  5. Full-run reference log and expected ranges published, or marked pending with an owner.
  6. Changelog entry added and "last verified" date set.
- **Review:** every change MUST be reviewed against this constitution. Complexity that violates
  a principle MUST be recorded in the plan's Complexity Tracking table with a justification and
  the simpler alternative that was rejected.
- **Freshness:** every chapter MUST be re-verified at least every 6 months. Breaking upstream
  changes MUST be logged in the changelog.

## Governance

- This constitution supersedes other project practices. When guidance conflicts, this document
  wins.
- **Amendments:** proposed by pull request that states the change, the rationale, and its impact
  on existing chapters and templates, including a migration note if chapters must change.
  Amendments take effect when merged.
- **Versioning:** semantic versioning. MAJOR = a principle removed or redefined incompatibly.
  MINOR = a principle or section added or materially expanded. PATCH = clarification or wording
  only.
- **Compliance:** `/speckit-plan` Constitution Checks, code review, and the automated chapter
  checks enforce these rules. Any unresolved violation blocks merge.

**Version**: 1.1.0 | **Ratified**: 2026-12-24 | **Last Amended**: 2026-12-24
