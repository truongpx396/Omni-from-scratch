# GENERATED from chapters/ch20_omni/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch20_omni (see its README for the explanation)."""

from omni.audio.speech_lm import AudioConnector, build_audio_encoder
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.omni_model.thinker import OmniThinker
from omni.video.avlm import VideoConnector
from omni.vision.vlm import ImageConnector, build_encoder, initialize


def assemble(cfg, tok, pretrained=True):
    """An OmniThinker: Chapter 06's model with image, audio and video connectors."""
    cfg.model.vocab_size = tok.vocab_size
    d = cfg.model.d_model
    image = ImageConnector(build_encoder(cfg.vision, pretrained), d, cfg.vision.projector,
                           cfg.vision.token_compress)
    audio = AudioConnector(build_audio_encoder(cfg.audio, pretrained), d, cfg.audio.frame_rate_hz)
    connectors = {"image": image, "audio": audio, "video": VideoConnector(image)}
    thinker = OmniThinker(ModernGPT(ModernConfig.from_config(cfg)), connectors,
                          {name: tok.special[f"<|{name}|>"] for name in connectors})
    return initialize(thinker, cfg, list(cfg.train.freeze), pretrained)


def omni_corpus(count=500, seed=0):
    """Text from every modality's data (and the chat template), for training one tokenizer."""
    import random

    from omni.data.multimodal.audio_text import synthetic
    from omni.data.multimodal.image_text import make_scene
    from omni.data.multimodal.video_text import make_clip
    from omni.eval.tasks.ifeval_mini import make_dialogue
    from omni.train.chat_template import render

    rng, lines = random.Random(seed), ["caption: transcribe:"]
    for i in range(count):
        scene, clip = make_scene(10**7 + i), make_clip(10**7 + i)
        lines += [scene["caption"]] + [f"{q['q']} {q['a']}" for q in scene["qa"] + clip["qa"]]
        lines += [synthetic("synthetic:commands", 10**7 + i)["text"], render(make_dialogue(rng))]
    return "\n".join(lines)
