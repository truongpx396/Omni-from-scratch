# Contract: Command-Line Interface

All learner-facing actions go through one entry point, `omni`, installed by `uv sync`. It is a
thin dispatcher: each subcommand maps to one readable module (`python -m omni.cli.<cmd>` works
too).

## Conventions

- `--config PATH` (required for training/eval): a TOML stage config.
- Overrides: trailing `section.key=value` pairs, type-checked against the config dataclass.
  Unknown keys → exit code 2 with a "did you mean…" hint.
- `--device {auto,cpu,cuda,mps}` (default `auto`).
- Output directory: `runs/<run_id>/` (`run_id` = `<stage>-<YYYYMMDD-HHMMSS>` unless `run.name`
  is set). It contains `config.resolved.toml`, `log.jsonl`, `checkpoints/`, and `report.json`
  when applicable.
- Exit codes: `0` ok · `1` runtime failure · `2` usage/config error · `3` failed check
  (tests/anatomy/drift) · `4` resource error (OOM, followed by the memory-saving checklist).
- Every command prints, at start, the resolved hardware, the config path, the seed, and the
  estimated time/memory.

## Learner commands

| Command | Purpose | Key args |
|---|---|---|
| `omni doctor` | Check Python/PyTorch/accelerator, free disk and RAM; recommend a track | — |
| `omni fetch <artifact-id>` | Download and verify a boundary artifact or dataset shard | `--dest`, `--mirror` |
| `omni data <recipe>` | Run a data recipe (download → filter → dedup → tokenize → pack) | `--config` |
| `omni tok-train` | Train a BPE tokenizer | `--config` |
| `omni train <stage>` | Train a stage: `pretrain`, `align`, `omni-pretrain`, `sft`, `lora`, `dpo`, `grpo`, `talker`, `codec`, `vq`, `imagegen`, `duplex` | `--config`, overrides, `--resume PATH` |
| `omni eval` | Run the evaluation harness → `report.json` + markdown table | `--config`, `--ckpt`, `--tasks` |
| `omni bench <technique>` | Efficiency benchmark vs. naive baseline (speed, memory, quality) | `--config`, `--steps` |
| `omni chat` | Terminal chat (text; `--audio` for mic/speaker; `--image PATH`) | `--ckpt` |
| `omni serve` | Local server + demo page (see [serving-api.md](./serving-api.md)) | `--ckpt`, `--port`, `--quant {none,int8,int4}` |
| `omni quantize` | Produce an int8/int4 checkpoint | `--ckpt`, `--mode` |
| `omni plan` | Compute planner: budget → model/data size, time, cost | `--gpu`, `--hours` or `--usd` |
| `omni speedrun` | Full capstone pipeline S0–S6 | `--tier {smoke,baseline,pro}`, `--from-scratch`, `--addons duplex,imagegen` |
| `omni submit` | Validate a report card and write a leaderboard entry file | `runs/<id>/report.json` |

## Maintainer / contributor commands

| Command | Purpose |
|---|---|
| `python tools/build_chapters.py [--check] [chNN...]` | Render notebook, README, summary, and library exports from chapter sources; `--check` fails on drift (exit 3) |
| `python tools/check_chapters.py` | Anatomy, ownership, import order, licenses, references count, `last_verified` freshness |
| `python tools/new_chapter.py <id> <slug>` | Scaffold a chapter from `templates/chapter/` |
| `python tools/check_links.py` | Monthly link check of `docs/resources.md` |

## Guarantees

- `omni speedrun --tier smoke` runs end to end on a laptop CPU in < 30 min (SC-003).
- Every `omni train` run is resumable from its last checkpoint with identical results given the
  same seed and hardware class (within the documented tolerance).
