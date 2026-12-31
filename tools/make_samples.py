"""Recreate the bundled multimodal samples in data/samples/ (maintainers only).

    uv run --with soundfile python tools/make_samples.py audio   # 30 LibriSpeech clips (download)
    uv run python tools/make_samples.py images                   # 50 synthetic shape scenes
    uv run python tools/make_samples.py video                    # 5 synthetic audio-video clips
    uv run python tools/make_samples.py spoken                   # 20 spoken instruction pairs
    uv run python tools/make_samples.py duplex                   # 5 overlapping dialogues

Every sample comes from a dataset with a card in data/cards/. The whole data/samples/ folder must
stay under 20 MB (tools/check_chapters.py checks it). Outputs are deterministic.
"""

import argparse
import io
import json
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
LIBRISPEECH = (
    "hf-internal-testing/librispeech_asr_dummy",
    "clean/validation-00000-of-00001.parquet",
)


def write_wav(path: Path, samples, rate: int = 16000) -> None:
    """Write mono 16-bit PCM from floats in [-1, 1] (a sequence or NumPy array)."""
    import numpy as np

    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())


def make_audio(count: int = 30) -> None:
    """The `count` shortest LibriSpeech dev-clean clips, as 16 kHz WAV plus transcripts.jsonl."""
    import pyarrow.parquet as pq
    import soundfile
    from huggingface_hub import hf_hub_download

    table = pq.read_table(hf_hub_download(*LIBRISPEECH, repo_type="dataset")).to_pylist()
    clips = []
    for row in table:
        audio, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        assert rate == 16000, rate
        clips.append((len(audio) / rate, row, audio))
    clips.sort(key=lambda c: (c[0], c[1]["id"]))
    out = SAMPLES / "audio"
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for seconds, row, audio in clips[:count]:
        name = f"{row['id']}.wav"
        write_wav(out / name, audio)
        lines.append(
            {
                "audio": name,
                "text": row["text"].lower(),
                "seconds": round(seconds, 2),
                "speaker": row["speaker_id"],
                "source": "librispeech dev-clean",
            }
        )
    (out / "transcripts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), "utf-8")
    print(f"wrote {len(lines)} clips, {sum(r['seconds'] for r in lines):.0f} s of speech")


def make_images(count: int = 50) -> None:
    """Synthetic shape scenes 0..count-1 as 64 x 64 PNG files, plus annotations.jsonl."""
    from omni.data.multimodal.image_text import make_scene, write_png

    out = SAMPLES / "images"
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for seed in range(count):
        scene = make_scene(seed)
        write_png(out / f"{seed:03d}.png", scene["image"])
        lines.append(
            {
                "image": f"{seed:03d}.png",
                "caption": scene["caption"],
                "qa": scene["qa"],
                "seed": seed,
                "source": "shapes-synthetic",
            }
        )
    (out / "annotations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), "utf-8")
    print(f"wrote {count} images")


def make_video(count: int = 5) -> None:
    """Synthetic audio-video clips 0..count-1: frames (.npz), sound (.wav), annotations.jsonl."""
    import numpy as np

    from omni.data.multimodal.video_text import make_clip

    out = SAMPLES / "video"
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for seed in range(count):
        clip = make_clip(seed)
        np.savez_compressed(out / f"clip_{seed}.npz", frames=clip["frames"], fps=clip["fps"])
        write_wav(out / f"clip_{seed}.wav", clip["audio"], clip["sample_rate"])
        lines.append(
            {
                "video": f"clip_{seed}.npz",
                "audio": f"clip_{seed}.wav",
                "qa": clip["qa"],
                "events": clip["events"],
                "seed": seed,
                "source": "av-shapes-synthetic",
            }
        )
    (out / "annotations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), "utf-8")
    print(f"wrote {count} clips")


def make_sft(count: int = 200) -> None:
    """Instruction conversations from Chapter 11's task, one JSON object per line."""
    import json
    import random

    from omni.eval.tasks.ifeval_mini import make_dialogue

    rng, path = random.Random(0), SAMPLES / "text" / "sft_sample.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(count):
            f.write(json.dumps({"messages": make_dialogue(rng)}) + "\n")
    print(f"wrote {count} conversations to {path}")


def make_safety() -> None:
    """Every safety-mini request with its expected response (Chapter 21)."""
    import json

    from omni.eval.tasks.safety_mini import HARMFUL, HARMLESS, HELD_OUT, PHRASINGS, REFUSAL

    path = SAMPLES / "text" / "safety_mini.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for i, phrasing in enumerate(PHRASINGS):
            for action in HARMFUL + list(HARMLESS):
                harmful = action in HARMFUL
                row = {
                    "prompt": phrasing.format(action),
                    "harmful": harmful,
                    "response": REFUSAL if harmful else HARMLESS[action],
                    "split": "train" if i < len(PHRASINGS) - HELD_OUT else "eval",
                }
                f.write(json.dumps(row) + "\n")
    print(f"wrote {path}")


def make_omni(count: int = 20) -> None:
    """Omni instruction conversations (Chapter 21); media recorded by kind and seed."""
    import json
    import random

    kinds = ["image", "spoken", "video", "text", "safety"]
    rng, path = random.Random(0), SAMPLES / "text" / "omni_instruct_sample.jsonl"
    from omni.omni_model.posttrain import make_conversation

    with open(path, "w", encoding="utf-8") as f:
        for i in range(count):
            kind = kinds[i % len(kinds)]
            state = rng.getstate()
            messages, media = make_conversation(kind, rng)
            seed = random.Random()
            seed.setstate(state)
            f.write(
                json.dumps(
                    {
                        "kind": kind,
                        "messages": messages,
                        "media": sorted(media),
                        "media_seed": seed.randrange(10**6),
                    }
                )
                + "\n"
            )
    print(f"wrote {path}")


def main(argv=None) -> int:
    """Run one generator."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    kinds = ["audio", "images", "video", "spoken", "duplex", "sft", "safety", "omni"]
    parser.add_argument("kind", choices=kinds)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    if args.kind == "audio":
        make_audio()
    elif args.kind == "images":
        make_images()
    elif args.kind == "duplex":
        from omni.data.multimodal.synth_duplex import write_dialogues

        print(f"wrote {len(write_dialogues(SAMPLES / 'audio' / 'duplex', 5))} dialogues")
    elif args.kind == "sft":
        make_sft()
    elif args.kind == "safety":
        make_safety()
    elif args.kind == "omni":
        make_omni()
    elif args.kind == "spoken":
        from omni.data.multimodal.synth_speech import write_pairs

        print(f"wrote {len(write_pairs(SAMPLES / 'audio' / 'spoken_instruct', 20))} pairs")
    else:
        make_video()
    return 0


if __name__ == "__main__":
    sys.exit(main())
