"""Reference checks for Appendix G that need neither the network nor the practitioner group."""

import random
import tomllib
from pathlib import Path

from omni.data.multimodal.synth_speech import instruction_pair

FOLDER = Path(__file__).resolve().parents[1]


def test_configs_name_a_model_lora_and_training_settings():
    for name in ("smoke", "full"):
        with open(FOLDER / "configs" / f"{name}.toml", "rb") as f:
            settings = tomllib.load(f)
        assert settings["model"]["id"] and settings["lora"]["r"] > 0
        assert settings["train"]["max_steps"] > 0 and settings["train"]["lr"] > 0


def test_held_out_instructions_differ_from_training_ones():
    train = {instruction_pair(random.Random(i)) for i in range(400)}
    held_out = [instruction_pair(random.Random(10**7 + i)) for i in range(30)]
    assert len(train) > 50 and sum(pair in train for pair in held_out) < len(held_out)
