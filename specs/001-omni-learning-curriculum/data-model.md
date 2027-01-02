# Phase 1 Data Model: Omni-from-Scratch Learning Curriculum

**Date**: 2026-12-24 | **Spec**: [spec.md](./spec.md) | **Research**: [research.md](./research.md)

These are the structured records the project stores in files (TOML/JSON/Markdown) and checks
automatically. Field types: `str`, `int`, `float`, `bool`, `date` (YYYY-MM-DD), `list[...]`,
`enum{...}`.

---

## 1. Chapter (`chapters/chNN_slug/chapter.toml`)

| Field | Type | Rules |
|---|---|---|
| `id` | str | `chNN` or appendix `appX`; unique; matches folder prefix |
| `slug` | str | kebab/snake, unique |
| `title` | str | ≤ 60 chars |
| `part` | enum{0, I, II, III, IV, V, appendix} | matches Chapter Map in spec |
| `order` | int | unique, ascending = reading order |
| `objectives` | list[str] | 3–6 items, each starts with a verb ("Build…", "Measure…") |
| `prerequisites` | list[chapter id] | what the learner should know first (not build order); each must have smaller `order` |
| `reading_minutes` | int | > 0 |
| `study_hours` | number | the learner's time: reading, running the cells, exercises; ≥ reading time; an estimate until the pilot study |
| `toc_title` | str, optional | a longer title for the README and roadmap tables |
| `gives` | str | what the learner has at the end, ≤ 90 chars (the roadmap row) |
| `tracks` | table track→enum{required, optional, skip} | must define all 4 tracks |
| `compute.smoke` | {hardware: str, minutes: float, note?: str} | minutes < 10 on `laptop-cpu` (FR-010) |
| `compute.notebook` | "cpu" \| "gpu" | the Colab or Kaggle runtime the notebook needs; "gpu" only if it trains models for minutes |
| `compute.full` | {hardware: str, hours: float, memory_gb: float, cost_usd: float, gpus?: int} | required unless chapter has no training; hardware is `laptop-cpu` or `rtx4090-24gb` (other GPUs' times are scaled from it) |
| `compute.full_note` | str, optional | anything else about the full run, shown after it |
| `compute.t4` | {text: str, short: str}, optional | replaces the estimated free-T4 time (in the chapter and in the roadmap) |
| `exports` | list[str] | library module paths written by this chapter (ownership, R3) |
| `boundary_in` | list[artifact id] | artifacts needed to start this chapter standalone (FR-004) |
| `boundary_out` | list[artifact id] | artifacts this chapter produces |
| `references` | list[str] | ≥ 3 for concept chapters (SC-012); anchors into `docs/resources.md` |
| `reused_components` | list[component id] | must exist in the Component registry (§8) |
| `status` | enum (see lifecycle) | — |
| `pilot` | bool, optional (default false) | true only for ch03, the reference chapter (FR-048) |
| `last_verified` | date | ≤ 6 months old for `published` (SC-011) |

**Relationships**: Chapter 1—n ExerciseSet, 1—n StageConfig, 1—n BonusTopic, n—n Artifact
(in/out), 1—n LibraryModule (owns).

**Lifecycle (`status`)**:

```
planned → drafted → verified → published ⇄ stale
             ↑          │                    │
             └── failing ←───────────────────┘
```

- `drafted`: chapter source exists; anatomy check may still fail.
- `verified`: anatomy + tests + smoke pass on 3 OSes; full-run reference log attached (or
  `pending` with owner); and this chapter's rows in `docs/targets.md` hold measured values
  (FR-049).
- `published`: listed on the docs site.
- `stale`: `last_verified` older than 6 months (set automatically by CI).
- `failing`: any gate fails; it returns to `verified` once fixed.

---

## 2. Learning Track (`curriculum/tracks.toml`)

| Field | Type | Rules |
|---|---|---|
| `id` | enum{laptop, single_gpu, scale_up, practitioner} | 4 fixed tracks (FR-002) |
| `title`, `audience` | str | — |
| `hardware` | str | e.g., "16 GB RAM laptop, no GPU" |
| `capstone_tier` | enum{smoke, baseline, pro, none} | laptop→smoke, single_gpu→baseline, scale_up→pro |
| `expected_hours` | int | study-time estimate |

The chapter membership is derived from each Chapter's `tracks` table (single source).

---

## 3. Stage Config (`chapters/*/configs/*.toml`, `speedrun/configs/*.toml`)

Typed sections (see [contracts/config-schema.md](./contracts/config-schema.md)):
`run`, `data`, `model`, `train`, `optim`, `precision`, `parallel`, `eval`, `log`, plus
modality-specific `vision`, `audio`, `video`, `talker`, `imagegen`.

| Rule | Detail |
|---|---|
| Variants | every training chapter: `smoke.toml` + `full.toml`. Capstone adds `baseline.toml`, `pro.toml`, `all_from_scratch.toml`, optional `duplex.toml`, `imagegen.toml` |
| Inheritance | `extends = "full.toml"` (one level only) to keep configs readable |
| Overrides | CLI `section.key=value`; unknown keys are an error |
| Seed | `run.seed` required |
| Saved copy | resolved config written next to every checkpoint |

---

## 4. Library Module (`omni/**.py`)

| Field | Type | Rules |
|---|---|---|
| `path` | str | unique |
| `owner` | chapter id | exactly one owner; generated from that chapter's export cells |
| `header` | str | auto-generated banner: "GENERATED from chapters/…/main.py: edit the chapter source" |

**Validation**: no module may be written by two chapters. A chapter may import only modules owned
by chapters with smaller `order` (or by itself). Both are enforced by `tools/check_chapters.py`.

**Extension points**: a later chapter changes earlier behavior only through hooks that the earlier
module exposes with no-op defaults (research R3). Example: the `TrainHooks` passed to
`omni/train/loop.py`. Hand-written `omni/cli/` and `omni/core/` are exempt from ownership, but not
from the import-order rule.

---

## 5. Artifact: checkpoint or processed dataset (`artifacts/manifest.toml`)

| Field | Type | Rules |
|---|---|---|
| `id` | str | `chNN/<name>` or `speedrun/<tier>/<stage>`, unique |
| `kind` | enum{checkpoint, dataset, tokenizer, codec} | — |
| `produced_by` | chapter id or speedrun stage | — |
| `config_sha` | str | hash of the resolved config |
| `data_version` | str | dataset card id + revision |
| `files` | list[{name, sha256, bytes}] | checksums verified on fetch |
| `urls` | list[str] | primary + mirrors |
| `license` | str | SPDX id or named license (FR-041) |

Format details: [contracts/artifact-manifest.md](./contracts/artifact-manifest.md).

---

## 6. Dataset Card (`data/cards/<id>.md` with TOML front matter)

| Field | Type | Rules |
|---|---|---|
| `id` | str | unique |
| `modality` | list[enum{text, image, audio, video, interleaved, speech-dialogue}] | — |
| `source_url` | str | — |
| `license` | str | must be open; NC licenses flagged `noncommercial = true` and never default |
| `size` | {items: int, bytes: int, hours?: float, tokens?: int} | — |
| `languages` | list[str] | BCP-47 |
| `alternative` | dataset id | required if gated or NC (edge case) |
| `smoke_sample` | path | under `data/samples/`; ≤ 20 MB total for all samples |
| `processing` | list[str] | filtering/dedup steps applied |

---

## 7. Exercise Set (`chapters/*/exercises/exercises.py`, `solutions/solutions.py`)

| Field | Type | Rules |
|---|---|---|
| `exercise_id` | str | `chNN.eK` |
| `difficulty` | enum{warmup, core, stretch} | each chapter has ≥ 1 warmup and ≥ 1 core |
| `auto_check` | bool | if true, a pytest in `tests/` grades it |
| `solution_ref` | str | anchor into `solutions.py` |

---

## 8. Reused Component registry (`omni/components.toml`)

| Field | Type | Rules |
|---|---|---|
| `id` | enum{vision_encoder, audio_encoder, speech_codec} | only these three may be reused (FR-042) |
| `name`, `version`, `source_url` | str | — |
| `license` | str | — |
| `from_scratch_alternative` | chapter id + artifact id | required (ch13 / ch14 / ch16) |

---

## 9. Speedrun Report Card (`runs/<run_id>/report.json`, leaderboard entries)

Schema: [contracts/report-card.schema.json](./contracts/report-card.schema.json).

Key fields:
- `run_id`, `tier` (smoke/baseline/pro/custom), `config_sha`, `seed`, `git_commit`;
- `hardware` (gpu model and count, cpu, memory);
- `wall_clock_hours`, `cost_usd` (+ pricing source);
- `from_scratch_mode` (default / all_from_scratch);
- `scores`: text, vision, speech_in (WER), speech_out (WER + MOS-proxy), omni (AV-QA);
- `latency`: first_token_ms, first_audio_ms;
- `memory`: peak_train_gb, infer_gb;
- `stages[]`: per-stage time, tokens, final loss.

**Validation**: `tier = baseline` requires `wall_clock_hours ≤ 24` or `cost_usd ≤ 50`;
`tier = pro` requires `≤ 8` or `≤ 300`. The leaderboard rejects entries without `config_sha`
and `git_commit`.

---

## 10. Reference Resource (`docs/resources.md`)

| Field | Type | Rules |
|---|---|---|
| `anchor` | str | stable heading anchor, cited by chapters |
| `name`, `url` | str | — |
| `kind` | enum{course, repo, paper, dataset, tool} | — |
| `checked` | date | link-check date (monthly CI link check) |

---

## 11. Run Log entry (`dev/LOG.md`)

Free-form markdown, one heading per experiment: date, question, change, result (numbers), decision.
Required for every change to reference configs (nanochat pattern).
