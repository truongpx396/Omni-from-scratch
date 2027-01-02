<!-- GENERATED from main.py: edit main.py, not this file -->
# Chapter 24: The omni speedrun

[Open in Colab](https://colab.research.google.com/github/truongpx396/Omni-from-scratch/blob/main/chapters/ch24_capstone/main.ipynb) · [Open in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/truongpx396/Omni-from-scratch/blob/main/chapters/ch24_capstone/main.ipynb) (free GPU notebooks)

**In one sentence:** you will train a whole omni model, from tokenizer to talking assistant, with
one command, and get a report card you can compare with anyone else's.

**Everyday analogy:** a relay race. Each runner (stage) carries the baton (a checkpoint) to the
next, a stopwatch times every leg, and the result goes on a public board.

## What you will build

```mermaid
flowchart LR
    S0[S0 tokenizer] --> S1[S1 text pretraining]
    S1 --> S2[S2 align connectors]
    S2 --> S3[S3 joint omni pretraining]
    S3 --> S4[S4 omni instruction tuning]
    S4 --> S5[S5 Talker]
    S5 --> S6[S6 evaluation and report card]
    S6 --> L[Leaderboard]
    classDef stage fill:#fff3bf,stroke:#f9a825
    classDef out fill:#ecdcff,stroke:#6a1b9a
    class S0,S1,S2,S3,S4,S5 stage
    class S6,L out
```

Every stage is a chapter you have already done: Chapter 02's tokenizer, Chapter 06's model,
Chapters 13 and 14's connectors, Chapter 20's joint training, Chapter 21's post-training, Chapter
17's Talker and Chapter 22's evaluation. The speedrun runs them in order, passes each checkpoint
to the next stage, times everything, and writes the report card that Chapter 22 defined.

## At a glance

| | |
|---|---|
| **You will** | read a speedrun config, run the stages with resume and time tracking, compare tiers, run the all-from-scratch mode and the add-ons, and submit a report card |
| **You need** | every chapter from 02 to 23 (the speedrun reuses their stages) |
| **Your time** | about 4 hours: reading takes about 60 minutes; the rest is running the cells and doing the exercises |
| **Runs on** | a free GPU notebook: Colab (T4 GPU) or Kaggle (GPU T4 x2). On a laptop CPU the smoke run takes about 8 minutes (this page's reduced run; the speedrun's smoke tier takes under 30 minutes). |
| **Full run** | Optional, and machine time: it trains while you do something else. About 24 hours on one 24 GB GPU: a rented RTX 4090 (about US$10), or about 35 hours on an L4 or A10G (US$26 to US$32). A free T4 would need about 150 hours, more than Kaggle's 30 free GPU hours a week: rent a GPU for this one. That is the baseline tier. The pro tier runs on one node with 8 H100 GPUs in at most 8 hours (at most US$300). |
| **Tracks** | required for every track |

## Setup

```python
import json
import os
import time
import tomllib
from pathlib import Path

import torch

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
ROOT = Path("../..").resolve()
```

## 1. A speedrun config

A speedrun config does not repeat what the chapters already say. It names, for each stage, the
chapter config to use and the few settings to change, plus a `shared` list applied to every stage
(the Thinker's size, so all stages agree). The tiers differ only in this file:

| Tier | Hardware | Limit | Thinker |
|---|---|---|---|
| smoke | a laptop CPU | under 30 minutes | 128 wide, 2 layers |
| baseline | one 24 GB GPU | 24 hours or US$50 | about 0.2B parameters, dense |
| pro | 8 × H100 | 8 hours or US$300 | about 0.8B parameters, mixture of experts |

```python
with open(ROOT / "speedrun" / "configs" / "smoke.toml", "rb") as f:
    smoke = tomllib.load(f)
print(json.dumps({k: smoke[k] for k in ("speedrun", "shared")}, indent=1))
print("stages:", {k: v.get("config", "built in") for k, v in smoke["stages"].items()})
```

## 2. The stages

Each stage is a small function: it loads its chapter config with the speedrun's settings, takes
the previous stage's checkpoint, runs the chapter's training function, and returns its own
checkpoint and final loss. Stage S0 trains one tokenizer on text and on every modality's words,
and every later stage uses it, so token ids mean the same thing from start to finish. This
becomes `omni/speedrun/stages.py`.

```python
from pathlib import Path


def stage_config(spec, run_dir, name, shared, extra=(), scale=1.0):
    """A stage's chapter config with the speedrun's overrides, saving under run_dir/name."""
    from omni.core.config import load_config

    overrides = [f"run.out_dir={run_dir}", f"run.name={name}", *shared,
                 *spec.get("overrides", []), *extra]
    cfg = load_config(Path(spec["root"]) / spec["config"], overrides)
    cfg.train.max_steps = max(1, round(cfg.train.max_steps * scale))
    cfg.eval.every_steps = min(cfg.eval.every_steps, cfg.train.max_steps)
    return cfg


def checkpoint(run_dir, name):
    """The last checkpoint folder of a stage's run."""
    return Path(run_dir) / name / "checkpoints" / "last"


def s0_tokenizer(run_dir, spec, outputs, shared, scale):
    """One byte-pair tokenizer for text and every modality's words."""
    from omni.omni_model.assemble import omni_corpus
    from omni.tokenizers.bpe import BPETokenizer

    text = (Path(spec["root"]) / spec["text"]).read_bytes()[:spec["text_bytes"]].decode(
        "utf-8", errors="ignore")
    tok = BPETokenizer.train(text + "\n" + omni_corpus(), spec["vocab_size"])
    path = Path(run_dir) / "S0" / "tokenizer.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(path)
    return str(path), None
```

Stages S1 to S4 call the training functions of Chapters 06, 20 and 21. S2 is Chapter 20's joint
training with the language model frozen and only images and speech in the mixture; S3 unfreezes
everything and adds text and video.

```python


def s1_text(run_dir, spec, outputs, shared, scale):
    """Chapter 06's model, pretrained on text with the shared tokenizer."""
    from omni.train.stages import pretrain_modern

    cfg = stage_config(spec, run_dir, "S1", shared, [f"data.tokenizer={outputs['S0']}"], scale)
    summary = pretrain_modern.run(cfg)
    return str(checkpoint(run_dir, "S1")), summary["final_loss"]


def omni_stage(name, run_dir, spec, outputs, shared, scale, previous):
    """Chapter 20's train_omni from the previous stage's checkpoint."""
    from omni.omni_model.balance import train_omni

    extra = [f"data.tokenizer={outputs['S0']}", f"train.init_from={outputs[previous]}"]
    cfg = stage_config(spec, run_dir, name, shared, extra, scale)
    summary = train_omni(cfg)[3]
    return str(checkpoint(run_dir, name)), summary["final_loss"]


def s2_align(run_dir, spec, outputs, shared, scale):
    """Connectors only, language model frozen (set by the stage's overrides)."""
    return omni_stage("S2", run_dir, spec, outputs, shared, scale, "S1")


def s3_joint(run_dir, spec, outputs, shared, scale):
    """Everything trains, on every modality."""
    return omni_stage("S3", run_dir, spec, outputs, shared, scale, "S2")


def s4_sft(run_dir, spec, outputs, shared, scale):
    """Chapter 21's omni instruction tuning."""
    from omni.omni_model.posttrain import train_omni_sft

    cfg = stage_config(spec, run_dir, "S4", shared, [f"train.init_from={outputs['S3']}"], scale)
    summary = train_omni_sft(cfg)[2]
    return str(checkpoint(run_dir, "S4")), summary["final_loss"]
```

S5 trains Chapter 16's codec and then Chapter 17's Talker on the frozen Thinker of S4. The Talker
takes over the Thinker's size and tokenizer from the S4 checkpoint.

```python


def s5_talker(run_dir, spec, outputs, shared, scale):
    """A codec (Chapter 16), then a Talker (Chapter 17) on the S4 Thinker."""
    from omni.audio.talker import train_talker
    from omni.core.config import load_config
    from omni.tokenizers.codec_scratch import train_codec

    codec_spec = {**spec, "config": spec["codec"], "overrides": spec.get("codec_overrides", [])}
    codec_cfg = stage_config(codec_spec, run_dir, "S5-codec", [], (), scale)
    codec = train_codec(codec_cfg)[0].eval()
    extra = [f"train.init_from={outputs['S4']}",
             f"talker.codec=scratch:{checkpoint(run_dir, 'S5-codec')}"]
    cfg = stage_config(spec, run_dir, "S5", [], extra, scale)
    cfg.model = load_config(Path(outputs["S4"]) / "config.resolved.toml").model
    summary = train_talker(cfg, codec=codec)[4]
    return str(checkpoint(run_dir, "S5")), summary["final_loss"]
```

S6 scores the final models with the tools of Chapters 17, 21 and 22, and fills the five score
groups of the report card: text, vision, speech in, speech out, omni. Speech out is scored by how
many held-out answers the Talker speaks frame-exact in the built-in voice; the latencies are
measured on the machine that ran the speedrun.

```python


def speech_out_scores(ckpt, n=10):
    """(share of answers spoken frame-exact, first-audio milliseconds) of a Thinker-Talker."""
    import random

    import torch

    from omni.audio.latency import LatencyMeter
    from omni.audio.streaming import generate_offline, stream_audio
    from omni.cli.chat import load_model
    from omni.data.multimodal.synth_speech import instruction_pair, speak

    model, tok, _ = load_model(Path(ckpt))
    texts = [instruction_pair(random.Random(10**7 + i))[1] for i in range(n)]
    exact = 0
    with torch.no_grad():
        for text in texts:
            want = model.codec.encode(torch.as_tensor(speak(text))[None], model.talker.K)[0]
            exact += torch.equal(generate_offline(model, tok.encode(text)), want)
    latency = LatencyMeter().measure(stream_audio(model, model.codec, tok.encode(texts[0])))
    return exact / n, latency["first_audio_ms"]
```

`s6_eval` gathers every score into the report card's five groups. It asks for transcripts in the
chat format that S4 taught. After instruction tuning, the Thinker no longer answers S3's bare
`transcribe:` prompt: our first smoke run scored a word error rate of 1.18 that way.

```python


def s6_eval(run_dir, spec, outputs, shared, scale):
    """{"scores", "latency"} for the report card, from the S4 Thinker and the S5 Talker."""
    from omni.audio.wer import wer
    from omni.core.checkpoint import load_checkpoint
    from omni.core.config import load_config
    from omni.data.multimodal.audio_text import synthetic
    from omni.eval.latency import generation_latency
    from omni.omni_model.assemble import assemble
    from omni.omni_model.posttrain import TRANSCRIBE, normalize, omni_chat_scores, omni_reply
    from omni.tokenizers.bpe import BPETokenizer

    folder, n = Path(outputs["S4"]), spec.get("items", 20)
    cfg = load_config(folder / "config.resolved.toml")
    tok = BPETokenizer.load(folder / "tokenizer.json")
    thinker = assemble(cfg, tok, pretrained=False)
    load_checkpoint(folder, thinker, restore_rng=False)
    chat = omni_chat_scores(thinker, tok, cfg, n)
    records = [synthetic("synthetic:commands", 10**7 + i) for i in range(n)]
    ask = [{"role": "user", "content": TRANSCRIBE}]
    heard = [normalize(omni_reply(thinker.eval(), tok, cfg, ask, {"audio": r["audio"]}))
             for r in records]
    error_rate = wer([r["text"] for r in records], heard)
    spoken, first_audio = speech_out_scores(outputs["S5"], max(2, n // 2))
    first_token = generation_latency(thinker.lm, tok.encode("Say moon two times."), 8)
    scores = {"text": {"ifeval_mini": chat["text"], "safety_mini": chat["safety"]},
              "vision": {"vqa_mini": chat["image"]},
              "speech_in": {"wer": error_rate, "spoken_instructions": chat["spoken"]},
              "speech_out": {"quality_proxy": spoken}, "omni": {"avqa_mini": chat["video"]}}
    latency = {"first_token_ms": first_token["first_token_ms"], "first_audio_ms": first_audio}
    return {"scores": scores, "latency": latency}, None


STAGES = {"S0": s0_tokenizer, "S1": s1_text, "S2": s2_align, "S3": s3_joint, "S4": s4_sft,
          "S5": s5_talker, "S6": s6_eval}
```

## 3. The orchestrator: run, time, resume

`run_speedrun` reads a speedrun config, runs the stages in order, and after each one writes
`stages/<id>.json` with its hours and final loss, and the stage's output to `outputs.json`. A
stopped run restarts with the same command: finished stages are skipped. `start_from` begins at a
later stage from a published checkpoint, such as `artifact:speedrun/baseline/S2`. At the end it
writes `report.json` with Chapter 22's report card and checks it against the schema. This becomes
`omni/speedrun/orchestrate.py`.

```python
import hashlib
import json
import time
import tomllib
from pathlib import Path

from omni.core.paths import REPO_ROOT
from omni.speedrun.stages import STAGES

ROOT = REPO_ROOT


def load_speedrun(path):
    """A speedrun config as a dict; `extends` merges a base file (one level), stage by stage."""
    path = Path(path)
    with open(path, "rb") as f:
        spec = tomllib.load(f)
    if "extends" in spec:
        base = load_speedrun(path.parent / spec.pop("extends"))
        for key in ("stages", "addons"):
            merged = {k: dict(v) for k, v in base.get(key, {}).items()}
            for name, part in spec.get(key, {}).items():
                merged[name] = {**merged.get(name, {}), **part}
            spec[key] = merged
        spec = {**base, **spec, "speedrun": {**base["speedrun"], **spec.get("speedrun", {})}}
    spec["sha"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return spec


def plan(start_from=None):
    """The stage ids to run, in order: all of them, or from start_from on."""
    ids = list(STAGES)
    return ids[ids.index(start_from):] if start_from else ids
```

The run itself, and the report card. Cost comes from the configured hardware's hourly price
(Chapter 09's table), so the report records what the run would cost to rent.

```python


def run_speedrun(config, out_dir="runs", run_id=None, addons=(), scale=1.0, start_from=None,
                 init=None, from_scratch=False):
    """Run (or resume) a speedrun; returns the report card (also written to report.json)."""
    from omni.core.estimate import HARDWARE

    spec = load_speedrun(config)
    meta = spec["speedrun"]
    run_dir = Path(out_dir).resolve() / (run_id or f"speedrun-{meta['tier']}")
    (run_dir / "stages").mkdir(parents=True, exist_ok=True)
    state_file = run_dir / "outputs.json"
    outputs = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    if start_from:  # begin later, from a published checkpoint of the stage before
        before = list(STAGES)[list(STAGES).index(start_from) - 1]
        outputs[before] = str(fetch_if_artifact(init))
    for sid in plan(start_from) + list(addons):
        record = run_dir / "stages" / f"{sid}.json"
        if record.exists() and sid in outputs:
            continue  # finished before a restart
        stage = {**spec["addons"][sid], "root": str(ROOT)} if sid in addons else {
            **spec["stages"][sid], "root": str(ROOT)}
        start = time.perf_counter()
        outputs[sid], loss = ADDONS[sid](run_dir, stage, outputs, spec["shared"], scale) \
            if sid in addons else STAGES[sid](run_dir, stage, outputs, spec["shared"], scale)
        hours = (time.perf_counter() - start) / 3600
        record.write_text(json.dumps({"id": sid, "hours": hours, **(
            {"final_loss": loss} if loss is not None else {})}), encoding="utf-8")
        state_file.write_text(json.dumps(outputs, indent=1), encoding="utf-8")
    hours = sum(json.loads(p.read_text())["hours"] for p in (run_dir / "stages").glob("*.json"))
    return write_report(run_dir, spec, outputs, hours, HARDWARE[meta["hardware"]], addons,
                        from_scratch)
```

`write_report` fills Chapter 22's report card from the S6 scores and the stage records, and
validates it. `fetch_if_artifact` downloads a published checkpoint when a stage starts from one.

```python


def fetch_if_artifact(spec):
    """A local checkpoint folder from 'artifact:<id>' (downloaded and verified) or a path."""
    if str(spec).startswith("artifact:"):
        from omni.core.artifacts import fetch
        return fetch(str(spec).removeprefix("artifact:"))
    return Path(spec)


def write_report(run_dir, spec, outputs, hours, hardware, addons=(), from_scratch=False):
    """The validated report card of a finished speedrun, written to run_dir/report.json."""
    from omni.core.report import build_report

    meta, evaluation = spec["speedrun"], outputs["S6"]
    scores = {**evaluation["scores"], **outputs.get("imagegen_scores", {})}
    return build_report(
        run_dir, tier=meta["tier"], seed=meta.get("seed", 0), config_sha=spec["sha"],
        from_scratch_mode="all_from_scratch" if from_scratch else "default",
        addons=list(addons), wall_clock_hours=hours,
        cost_usd=round(hours * hardware.usd_per_hour, 4),
        pricing_source="docs/hardware-and-cost.md (December 2026)",
        hardware={"gpu": meta["hardware"], "gpu_count": meta.get("gpu_count", 0)},
        scores=scores, latency={**evaluation["latency"], "measured_on": meta["hardware"]})
```

## 4. Add-ons

Two add-ons run after the main stages when asked: `imagegen` trains Chapter 19's flow head and
reports its faithfulness, and `duplex` trains Chapter 18's full-duplex model on the S5 codec. A
third, a second language, is a recipe (bonus 01).

```python


def addon_imagegen(run_dir, spec, outputs, shared, scale):
    """Chapter 19's caption-to-image flow head; its faithfulness joins the report card."""
    import numpy as np
    import torch

    from omni.data.multimodal.image_text import make_scene
    from omni.imagegen.faithfulness import faithfulness
    from omni.imagegen.flow_head import train_imagegen
    from omni.imagegen.sampler import generate_images
    from omni.speedrun.stages import checkpoint, stage_config

    cfg = stage_config(spec, run_dir, "imagegen", [], (), scale)
    model, tok, summary = train_imagegen(cfg)
    tests = [make_scene(10**7 + 5000 + i) for i in range(32)]
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(tok.encode(s["caption"])) for s in tests],
                                          batch_first=True, padding_value=tok.special["<|pad|>"])
    images = generate_images(model.eval(), ids, cfg.imagegen.sampling_steps, cfg.imagegen.cfg_scale,
                             torch.Generator().manual_seed(0))
    outputs["imagegen_scores"] = {"imagegen": {"faithfulness": float(np.mean(
        [faithfulness(im, s["caption"]) for im, s in zip(images, tests, strict=True)]))}}
    return str(checkpoint(run_dir, "imagegen")), summary["final_loss"]


def addon_duplex(run_dir, spec, outputs, shared, scale):
    """Chapter 18's full-duplex model, on the codec that stage S5 trained."""
    from omni.audio.duplex import train_duplex
    from omni.audio.talker import load_codec
    from omni.speedrun.stages import checkpoint, stage_config

    extra = [f"talker.codec=scratch:{checkpoint(run_dir, 'S5-codec')}"]
    cfg = stage_config(spec, run_dir, "duplex", [], extra, scale)
    summary = train_duplex(cfg, load_codec(cfg.talker.codec, cfg).eval())[-1]
    return str(checkpoint(run_dir, "duplex")), summary["final_loss"]


ADDONS = {"imagegen": addon_imagegen, "duplex": addon_duplex}
```

## 5. Run it

From the command line, one command runs a tier and resumes it after a stop:

```bash
omni speedrun --tier smoke                     # a laptop, under 30 minutes
omni speedrun --tier baseline                  # one 24 GB GPU, at most 24 hours or US$50
omni speedrun --tier baseline --from-scratch   # no reused encoders
omni speedrun --tier smoke --addons imagegen,duplex
```

Here we run the smoke tier with every stage's steps scaled down to a fifth, so the page finishes
in a few minutes. The scores will be low; the point is to see every stage hand over to the next.

```python
from omni.speedrun.orchestrate import run_speedrun

SCALE = 0.01 if SMOKE else 0.2
start = time.perf_counter()
report = run_speedrun(ROOT / "speedrun" / "configs" / "smoke.toml", out_dir=ROOT / "runs",
                      run_id=f"ch24-smoke-x{SCALE:g}", scale=SCALE)
print(f"finished in {(time.perf_counter() - start) / 60:.1f} minutes")
for stage in report["stages"]:
    print(f"  {stage['id']}: {60 * stage['hours']:5.1f} min, final loss {stage.get('final_loss')}")
```

## 6. Reading the report card

`report.json` follows the schema in `contracts/report-card.schema.json`. The parts that matter
most:

- **scores:** one group per modality. Text: instruction following and safety; vision: questions
  about pictures; speech in: word error rate (lower is better) and spoken instructions; speech
  out: the share of answers spoken exactly; omni: questions about clips.
- **latency:** time to the first token and to the first audio, on the machine that ran it.
- **wall_clock_hours and cost_usd:** the whole run, priced by the hardware's hourly rate.
- **git_commit and config_sha:** what exactly ran, so anyone can repeat it.

```python
print(json.dumps({k: report[k] for k in ("tier", "wall_clock_hours", "cost_usd", "scores",
                                          "latency")}, indent=1))
```

## 7. Tiers, from scratch, and add-ons

The tiers differ only in their config. The baseline's Thinker has about 0.2B parameters, with
reused encoders (SigLIP2 and Whisper) and Mimi for speech. The pro tier's is a mixture of experts
of about 0.8B parameters (0.2B active). It trains with fully sharded data parallel (FSDP) and
expert parallelism (Chapter 10), with no stage code changed. `--from-scratch` switches to
`all_from_scratch.toml`, which extends the baseline and replaces every reused part with this
course's own (Chapter 13's ViT, Chapter 14's audio encoder, Chapter 16's codec). The report card
records which mode ran, so the leaderboard compares like with like.

Estimate a tier before paying for it: each stage's config gives an estimate (Chapter 09), and
the totals must fit the tier's limits.

```python
from omni.core.config import load_config
from omni.core.estimate import estimate

baseline = tomllib.loads((ROOT / "speedrun" / "configs" / "baseline.toml").read_text())
total_hours = total_usd = 0.0
for sid, stage in baseline["stages"].items():
    if "config" not in stage:
        continue
    cfg = load_config(ROOT / stage["config"], [*baseline["shared"], *stage.get("overrides", [])])
    e = estimate(cfg, baseline["speedrun"]["hardware"])
    total_hours, total_usd = total_hours + e["minutes"] / 60, total_usd + e["cost_usd"]
    print(f"{sid}: {e['minutes'] / 60:5.1f} h, US${e['cost_usd']:6.2f}, {e['params_m']:.0f}M")
print(f"baseline estimate: {total_hours:.1f} h, US${total_usd:.2f} (limits: 24 h or US$50)")
```

## 8. The leaderboard

`omni submit runs/<id>/report.json` validates a report card (schema, tier limits, a commit and a
config hash) and writes it to `leaderboard/entries/<run_id>.json`. Open a pull request with that
file; the repository's automatic checks validate every entry, and `tools/build_leaderboard.py`
rebuilds `LEADERBOARD.md`, grouped by tier and sorted by omni score, then time.

The function below runs a speedrun from the command line's settings. It goes into `summary.py`.

```python
def main(argv=None):
    """Run a speedrun tier (optionally scaled down) and print its report card's scores."""
    import argparse

    from omni.speedrun.orchestrate import run_speedrun

    parser = argparse.ArgumentParser(description="Chapter 24: the omni speedrun")
    parser.add_argument("--tier", default="smoke", help="smoke, baseline or pro")
    parser.add_argument("--scale", type=float, default=1.0, help="multiply every stage's steps")
    parser.add_argument("--out", default=None, help="where runs go (default: runs/)")
    args = parser.parse_args(argv)
    from omni.core.paths import REPO_ROOT as root
    report = run_speedrun(root / "speedrun" / "configs" / f"{args.tier}.toml",
                          args.out or root / "runs", f"ch24-{args.tier}-x{args.scale:g}",
                          scale=args.scale)
    print(f"{report['wall_clock_hours'] * 60:.1f} minutes; scores {report['scores']}")
```

Run it here: the run above is reused, since every stage already finished.

```python
main(["--scale", f"{SCALE:g}"])
```

## Good practices and common pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| A stage fails after hours | Earlier stages were not saved, or the run cannot resume | Keep `stages/*.json` and `outputs.json`; rerun the same command |
| Stages disagree about the vocabulary | Each stage trained its own tokenizer | Train one in S0 and pass it to every stage (`data.tokenizer`) |
| The tier's limit is blown | The estimate was skipped | Sum every stage's estimate before the run; check speed with `omni bench` |
| A great score that nobody can repeat | Missing commit or config hash, changed data | Submit only reports with `git_commit` and `config_sha`; pin data versions |
| Text gets worse in later stages | Too little text in S3 and S4 | Use Chapter 21's text regression guard in every speedrun |

## Scale-up path

- **The baseline run:** `omni speedrun --tier baseline` on one 24 GB GPU; publish each stage's
  checkpoint as `speedrun/baseline/S<k>` so others can start at any stage.
- **The pro run:** 8 × H100 with FSDP and expert parallelism; every score should beat the
  baseline.
- **Your own tier:** copy a config, change the budget and the Thinker's size, and submit; the
  leaderboard groups runs by tier.

## Recap

- The speedrun chains the course's stages S0 to S6, passing a checkpoint from each to the next.
- One tokenizer from S0 keeps token ids the same in every stage.
- Each stage records its time and loss; a stopped run resumes where it stopped.
- Tiers differ only by config: model size, steps, hardware, reused or from-scratch parts.
- The report card records scores, latency, cost and exactly what ran, for a fair leaderboard.

## Exercises

[Open the exercises in Colab](https://colab.research.google.com/github/truongpx396/Omni-from-scratch/blob/main/chapters/ch24_capstone/exercises/exercises.ipynb) · [Open them in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/truongpx396/Omni-from-scratch/blob/main/chapters/ch24_capstone/exercises/exercises.ipynb)

Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.

1. **Warm-up:** read a report card and summarize it in one line.
2. **Core:** plan an ablation: the stages to rerun when you remove stage S2.
3. **Stretch:** design your own tier: scale a speedrun config to a new budget.

## Further reading

- [Minimal codebases](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line):
  nanochat's speedrun and modded-nanogpt's leaderboard inspired this chapter.
- [Omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures): the
  models whose recipes the tiers echo.
- [Evaluation](../../docs/resources.md#11-evaluation): what the report card measures, and its
  limits.

## Feedback

How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
your time, and how often you re-read. Name the chapter in the form; your answers shape the
next release.

[feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
