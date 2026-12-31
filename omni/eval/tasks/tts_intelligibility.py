# GENERATED from chapters/ch22_eval/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch22_eval (see its README for the explanation)."""

import random
from pathlib import Path

import torch

from omni.audio.wer import wer
from omni.core.paths import REPO_ROOT

MODEL_KINDS, GROUP = {"speech-out"}, "speech_out"
DEFAULT_ASR = REPO_ROOT / "runs" / "ch14-smoke" / "checkpoints" / "last"


@torch.no_grad()
def run(bundle, n=None, asr=None):
    """{"asr_wer": WER on the model's speech, "asr_wer_reference": WER on the clean voice}."""
    from omni.audio.asr import transcribe
    from omni.audio.streaming import generate_offline
    from omni.data.multimodal.synth_speech import instruction_pair, speak
    from omni.eval.harness import load_bundle

    asr = Path(asr or DEFAULT_ASR)
    if not (asr / "model.safetensors").exists():
        raise LookupError(f"needs a speech recognizer checkpoint (Chapter 14), such as {asr}")
    recognizer = load_bundle(asr).model
    texts = [instruction_pair(random.Random(10**7 + i))[1] for i in range(n or 20)]
    waves = [bundle.model.codec.decode(generate_offline(
        bundle.model, bundle.tok.encode(t))[None].cpu())[0] for t in texts]
    clean = [torch.as_tensor(speak(t)) for t in texts]
    return {"asr_wer": wer(texts, transcribe(recognizer, waves)),
            "asr_wer_reference": wer(texts, transcribe(recognizer, clean))}
