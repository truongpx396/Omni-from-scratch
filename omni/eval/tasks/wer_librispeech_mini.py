# GENERATED from chapters/ch22_eval/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch22_eval (see its README for the explanation)."""

from omni.data.multimodal.audio_text import load_audio_records, synthetic

MODEL_KINDS, GROUP = {"audio", "asr"}, "speech_in"


def records_for(cfg, n, path=None):
    """n held-out utterances: from a .jsonl of LibriSpeech-style records, or synthetic tones."""
    if path:
        return load_audio_records(path)[:n]
    source = cfg.data.path if str(cfg.data.path).startswith("synthetic:") else "synthetic:tones"
    return [synthetic(source, 10**7 + i) for i in range(n)]


def run(bundle, n=None, path=None):
    """{"wer": word error rate} of the model's transcripts."""
    records = records_for(bundle.cfg, n or 64, path)
    if bundle.kind == "asr":
        from omni.audio.asr import evaluate_wer
        return {"wer": evaluate_wer(bundle.model, records)[0]}
    from omni.audio.speech_lm import speech_wer
    window = bundle.cfg.audio.window_seconds
    return {"wer": speech_wer(bundle.model, bundle.tok, records, window)[0]}
