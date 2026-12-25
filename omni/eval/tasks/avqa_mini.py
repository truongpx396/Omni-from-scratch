# GENERATED from chapters/ch22_eval/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch22_eval (see its README for the explanation)."""

MODEL_KINDS, GROUP = {"video"}, "omni"


def run(bundle, n=None):
    """{"avqa_mini": accuracy} on held-out clips."""
    from omni.data.multimodal.video_text import make_clip
    from omni.video.avlm import av_accuracy

    clips = [make_clip(10**7 + i) for i in range(n or 20)]
    return {"avqa_mini": av_accuracy(bundle.model, bundle.tok, clips, bundle.cfg)["all"]}
