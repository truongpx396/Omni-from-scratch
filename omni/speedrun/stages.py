# GENERATED from chapters/ch24_capstone/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch24_capstone (see its README for the explanation)."""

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
