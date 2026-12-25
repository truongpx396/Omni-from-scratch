"""Training stages, one module per stage: `omni/train/stages/<stage>.py`.

Each stage module is generated from the chapter that teaches it and exposes::

    def run(config, resume=None, hooks=None, device="cpu") -> dict

`omni train <stage>` finds the module by name. Hyphens in stage names map to underscores, so
`omni train omni-pretrain` loads `omni/train/stages/omni_pretrain.py`.
"""

import importlib
import pkgutil

from omni.core.errors import ConfigError

# Stage -> the chapter that adds it. Used to explain what is missing before a chapter exists.
KNOWN_STAGES = {
    "pretrain": "05",
    "pretrain-modern": "06",
    "sft": "11",
    "lora": "11",
    "dpo": "12",
    "grpo": "12",
    "align": "13",
    "vlm-sft": "13",
    "asr": "14",
    "speech-in-sft": "14",
    "av-sft": "15",
    "vq": "16",
    "codec": "16",
    "talker": "17",
    "duplex": "18",
    "imagegen": "19",
    "omni-pretrain": "20",
    "omni-sft": "21",
}


def available_stages() -> list[str]:
    """Stage names whose modules exist right now."""
    names = [m.name.replace("_", "-") for m in pkgutil.iter_modules(__path__)]
    return sorted(names)


def load_stage(name: str):
    """Import a stage module, or raise ConfigError explaining which chapter adds it."""
    module_name = name.replace("-", "_")
    if name.replace("_", "-") in available_stages():
        module = importlib.import_module(f"{__name__}.{module_name}")
        if not hasattr(module, "run"):
            raise ConfigError(f"stage module {module_name}.py has no run(config, resume=None, ...)")
        return module
    lines = []
    for stage, chapter in sorted(KNOWN_STAGES.items(), key=lambda kv: (kv[1], kv[0])):
        status = "available" if stage in available_stages() else f"added in Chapter {chapter}"
        lines.append(f"  {stage:<15} {status}")
    if name in KNOWN_STAGES:
        head = f"stage `{name}` is added in Chapter {KNOWN_STAGES[name]}; it is not available yet."
    else:
        head = f"unknown stage `{name}`."
    raise ConfigError(head + " Stages:\n" + "\n".join(lines))
