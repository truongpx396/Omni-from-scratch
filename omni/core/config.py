"""Typed stage configs loaded from TOML (contracts/config-schema.md, research R5).

Usage::

    cfg = load_config("configs/smoke.toml", ["optim.lr=1e-3", "run.name=demo"])
    cfg.optim.lr        # 0.001
    save_resolved(cfg, run_dir)   # writes run_dir/config.resolved.toml

Rules:
- Relative file paths in a config (data.path, data.tokenizer, ...) are relative to the repository
  root. Use `cfg.resolve(cfg.data.path)` to get the real path.
- Unknown sections or keys are errors, with a "did you mean ..." hint.
- `extends = "other.toml"` inherits from one other file. Only one level is allowed.
- Overrides look like `section.key=value`. Values are parsed as TOML, so `1e-3`, `true`, and
  `["a", "b"]` work. Anything that is not valid TOML is treated as a string.
"""

import dataclasses
import difflib
import hashlib
import tomllib
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomli_w

from omni.core.errors import ConfigError

COMPONENTS_PATH = Path(__file__).resolve().parents[1] / "components.toml"


# --------------------------------------------------------------------------------------------
# Sections. Defaults are small and safe; every chapter config states what it needs.
# --------------------------------------------------------------------------------------------


@dataclass
class RunConfig:
    """Run identity and reproducibility settings."""

    name: str | None = None
    seed: int | None = None  # required: see validate()
    out_dir: str = "runs"
    tier: str = "custom"  # smoke | baseline | pro | custom
    from_scratch: bool = False  # true in all_from_scratch configs (no reused components)


@dataclass
class DataConfig:
    """Datasets and how sequences are built."""

    mixture: list = field(default_factory=list)  # [{card = "...", weight = 0.5}, ...]
    seq_len: int = 1024
    pack: bool = False
    path: str | None = None  # a local file or folder, for small chapter datasets
    max_bytes: int | None = None  # use only the first N bytes of `path` (smoke runs)
    tokenizer: str | None = None  # a tokenizer.json file; trained on the fly when missing
    val_fraction: float = 0.01  # share of tokens held out for validation


@dataclass
class ModelConfig:
    """Model shape. `arch` names which builder to use."""

    arch: str = "gpt_classic"
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int | None = None  # grouped-query attention when smaller than n_heads
    ffn: str = "gelu"
    norm: str = "layernorm"
    qk_norm: bool = False
    pos: str = "learned"
    moe: dict = field(default_factory=lambda: {"enabled": False, "n_experts": 8, "top_k": 2})
    vocab_size: int = 32768
    dropout: float = 0.0


@dataclass
class VisionConfig:
    """Vision encoder and connector."""

    encoder: str | None = None  # "reused:vision_encoder", "scratch" (new), "scratch:ch13/vit-tiny"
    projector: str = "mlp2"
    token_compress: str = "none"  # none | pixel_shuffle_2x2 (2 x 2 patches -> 1 token)
    freeze_encoder: bool = True
    image_size: int = 224  # square images, in pixels
    patch_size: int = 16
    width: int = 192  # a from-scratch encoder's size (Chapter 13's ViT)
    layers: int = 4
    heads: int = 3


@dataclass
class AudioConfig:
    """Audio encoder."""

    encoder: str | None = None  # "reused:audio_encoder", "scratch" (new), "scratch:ch14/audio-enc"
    frame_rate_hz: float = 12.5
    freeze_encoder: bool = True
    sample_rate: int = 16000
    window_seconds: float = 0.0  # pad every clip to this length (Whisper: 30); 0: to the longest
    n_mels: int = 80
    width: int = 256  # a from-scratch encoder's size (Chapter 14)
    layers: int = 4
    heads: int = 4


@dataclass
class VideoConfig:
    """Video frame sampling."""

    fps: float = 2.0
    max_frames: int = 32


@dataclass
class TalkerConfig:
    """The speech generator."""

    codec: str | None = None  # "reused:speech_codec" or "scratch:ch16/rvq-codec"
    n_codebooks: int = 8
    pattern: str = "delay"  # delay | depth
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    cond_len: int = 16  # Thinker hidden states the Talker reads, padded to this many tokens


@dataclass
class CodecConfig:
    """Discrete tokenizers (Chapter 16): vector-quantized images and a neural speech codec."""

    codebook_size: int = 1024
    n_codebooks: int = 8  # residual codebooks per frame (1 for an image tokenizer)
    dim: int = 64  # width of the vectors being quantized
    width: int = 32  # channels of the first convolution
    strides: list = field(default_factory=lambda: [4, 4, 8, 10])  # 16 kHz / 1280 = 12.5 Hz
    sample_rate: int = 16000
    crop_seconds: float = 1.28  # training clips are cut to this length


@dataclass
class ImagegenConfig:
    """The image-generation head."""

    head: str = "flow"  # flow | ar
    image_size: int = 64
    latent_channels: int = 4
    sampling_steps: int = 50
    cfg_scale: float = 3.0


@dataclass
class LoraConfig:
    """Low-rank adapters (Chapter 11)."""

    r: int = 8
    alpha: float = 16.0
    targets: str = "attention"  # attention | all-linear
    dropout: float = 0.0


@dataclass
class DPOConfig:
    """Direct preference optimization (Chapter 12)."""

    beta: float = 0.1
    nll_weight: float = 1.0  # fine-tuning loss on the chosen answers, so they do not fall too
    pairs: int = 256  # on-policy pairs to sample before training
    samples: int = 4  # answers sampled per problem when building pairs


@dataclass
class GRPOConfig:
    """Group relative policy optimization (Chapter 12); train.batch_size is prompts per step."""

    group_size: int = 8
    max_new_tokens: int = 16
    temperature: float = 1.0
    kl_coef: float = 0.04
    clip: float = 0.2
    format_weight: float = 0.1  # reward bonus for ending with '#### <number>'


@dataclass
class TrainConfig:
    """What to train and for how long."""

    stage: str = "pretrain"
    max_steps: int = 1000
    batch_tokens: int = 65536
    batch_size: int | None = None
    grad_accum: int = 1
    grad_checkpointing: bool = False
    save_every: int = 0  # also save a checkpoint every N steps (0: only when evaluating)
    freeze: list = field(default_factory=list)
    init_from: str | None = None


@dataclass
class OptimConfig:
    """Optimizer and learning-rate schedule."""

    name: str = "adamw"  # adamw | muon+adamw | sgd
    lr: float = 3e-4
    muon_lr: float = 0.02
    fused: bool = False  # one fused kernel for the AdamW update (Chapter 08)
    weight_decay: float = 0.1
    betas: list = field(default_factory=lambda: [0.9, 0.95])
    schedule: str = "cosine"  # cosine | wsd | constant
    warmup_steps: int = 100
    grad_clip: float = 1.0


@dataclass
class PrecisionConfig:
    """Numeric precision and kernels."""

    dtype: str = "fp32"  # fp32 | bf16 | fp16 | fp8 | auto (bf16 where fast, else fp16 on CUDA)
    compile: bool = False
    attention: str = "sdpa"  # naive | sdpa


@dataclass
class ParallelConfig:
    """Multi-device strategy."""

    strategy: str = "single"  # single | ddp | fsdp | fsdp+ep
    world_size: int = 1


@dataclass
class EvalConfig:
    """Evaluation during and after training."""

    every_steps: int = 500
    iters: int = 20  # batches averaged for one validation loss
    tasks: list = field(default_factory=list)


@dataclass
class SweepConfig:
    """A scaling sweep (Chapter 09): one model per width, tokens in proportion to its size."""

    widths: list = field(default_factory=list)  # d_model of each sweep model
    tokens_per_param: float = 20.0  # training tokens per non-embedding parameter
    head_dim: int = 16  # n_heads = d_model // head_dim, so every head has the same size
    predict_factor: float = 10.0  # predict a run with this many times the largest compute


@dataclass
class LogConfig:
    """Logging."""

    every_steps: int = 10
    backend: str = "jsonl"  # jsonl | wandb


@dataclass
class Config:
    """A complete stage config: one attribute per section."""

    run: RunConfig = field(default_factory=RunConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    talker: TalkerConfig = field(default_factory=TalkerConfig)
    codec: CodecConfig = field(default_factory=CodecConfig)
    imagegen: ImagegenConfig = field(default_factory=ImagegenConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    dpo: DPOConfig = field(default_factory=DPOConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    precision: PrecisionConfig = field(default_factory=PrecisionConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    log: LogConfig = field(default_factory=LogConfig)
    source: str | None = field(default=None, repr=False)  # the file it was loaded from

    def resolve(self, path: str | Path) -> Path:
        """Resolve a path from a config. Relative paths are relative to the repository root.

        The root is the nearest folder above the config file that holds pyproject.toml, so the
        same config works from any working directory.
        """
        path = Path(path)
        if path.is_absolute():
            return path
        start = Path(self.source).resolve().parent if self.source else Path.cwd()
        for folder in (start, *start.parents):
            if (folder / "pyproject.toml").exists():
                return folder / path
        return Path.cwd() / path

    def to_dict(self) -> dict:
        """Plain nested dict, without `source` and without unset (None) values."""
        out = {}
        for f in dataclasses.fields(self):
            if f.name == "source":
                continue
            section = dataclasses.asdict(getattr(self, f.name))
            out[f.name] = {k: v for k, v in section.items() if v is not None}
        return out

    def to_toml(self) -> str:
        """Canonical TOML text: sections and keys sorted, so equal configs give equal text."""
        return tomli_w.dumps(_sorted(self.to_dict()))


SECTIONS = {f.name: f.type for f in dataclasses.fields(Config) if f.name != "source"}

CHOICES = {
    ("run", "tier"): {"smoke", "baseline", "pro", "custom"},
    ("precision", "dtype"): {"fp32", "bf16", "fp16", "fp8", "auto"},
    ("precision", "attention"): {"naive", "sdpa"},
    ("parallel", "strategy"): {"single", "ddp", "fsdp", "fsdp+ep"},
    ("optim", "name"): {"adamw", "muon+adamw", "sgd"},
    ("optim", "schedule"): {"cosine", "wsd", "constant"},
    ("talker", "pattern"): {"delay", "depth"},
    ("imagegen", "head"): {"flow", "ar"},
    ("lora", "targets"): {"attention", "all-linear"},
    ("log", "backend"): {"jsonl", "wandb"},
    ("model", "pos"): {"learned", "rope", "mrope", "none"},
    ("vision", "token_compress"): {"none", "pixel_shuffle_2x2"},
    ("vision", "projector"): {"mlp2", "linear"},
}

REUSABLE_FIELDS = [("vision", "encoder"), ("audio", "encoder"), ("talker", "codec")]


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------


def load_config(path: str | Path, overrides: typing.Iterable[str] = ()) -> Config:
    """Load a TOML config, apply `section.key=value` overrides, and validate it."""
    path = Path(path)
    raw = _read_toml(path)
    if "extends" in raw:
        base_path = (path.parent / raw.pop("extends")).resolve()
        base = _read_toml(base_path)
        if "extends" in base:
            raise ConfigError(
                f"{path}: `extends` may only go one level deep, but {base_path.name} "
                "also extends another file"
            )
        raw = _deep_merge(base, raw)
    cfg = _from_dict(raw, where=str(path))
    cfg.source = str(path)
    for override in overrides:
        _apply_override(cfg, override)
    validate(cfg)
    return cfg


def save_resolved(cfg: Config, directory: str | Path) -> Path:
    """Write the fully resolved config to `directory/config.resolved.toml`."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / "config.resolved.toml"
    out.write_text(cfg.to_toml(), encoding="utf-8")
    return out


def config_sha(cfg: Config) -> str:
    """SHA-256 of the canonical resolved TOML. Equal settings give an equal hash."""
    return hashlib.sha256(cfg.to_toml().encode("utf-8")).hexdigest()


def _read_toml(path: Path) -> dict:
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: invalid TOML: {exc}") from None


def _deep_merge(base: dict, child: dict) -> dict:
    out = dict(base)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _sorted(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _sorted(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [_sorted(v) for v in value]
    return value


def _suggest(name: str, options: typing.Iterable[str]) -> str:
    close = difflib.get_close_matches(name, list(options), n=1)
    return f" (did you mean `{close[0]}`?)" if close else ""


def _from_dict(raw: dict, where: str) -> Config:
    cfg = Config()
    for section, values in raw.items():
        if section not in SECTIONS:
            raise ConfigError(f"{where}: unknown section [{section}]{_suggest(section, SECTIONS)}")
        if not isinstance(values, dict):
            raise ConfigError(f"{where}: [{section}] must be a table of settings")
        for key, value in values.items():
            _set_field(cfg, section, key, value, where)
    return cfg


def _set_field(cfg: Config, section: str, key: str, value: Any, where: str) -> None:
    obj = getattr(cfg, section)
    hints = typing.get_type_hints(type(obj))
    if key not in hints:
        raise ConfigError(f"{where}: unknown key `{section}.{key}`{_suggest(key, hints)}")
    expected = hints[key]
    if not _type_ok(value, expected):
        raise ConfigError(
            f"{where}: `{section}.{key}` expects {_type_name(expected)}, got {value!r}"
        )
    if expected is float and isinstance(value, int):
        value = float(value)
    setattr(obj, key, value)


def _apply_override(cfg: Config, override: str) -> None:
    where = f"override `{override}`"
    if "=" not in override or "." not in override.split("=", 1)[0]:
        raise ConfigError(f"{where}: overrides must look like section.key=value")
    dotted, raw_value = override.split("=", 1)
    parts = dotted.strip().split(".")
    value = _parse_value(raw_value.strip())
    section = parts[0]
    if section not in SECTIONS:
        raise ConfigError(f"{where}: unknown section [{section}]{_suggest(section, SECTIONS)}")
    if len(parts) == 2:
        _set_field(cfg, section, parts[1], value, where)
        return
    # Deeper keys address entries of a table-valued field, e.g. model.moe.top_k=4.
    obj = getattr(cfg, section)
    table = getattr(obj, parts[1], None)
    if not isinstance(table, dict):
        raise ConfigError(f"{where}: `{section}.{parts[1]}` is not a table")
    for part in parts[2:-1]:
        table = table.setdefault(part, {})
    last = parts[-1]
    if last not in table:
        raise ConfigError(f"{where}: unknown key `{dotted}`{_suggest(last, table)}")
    if not _type_ok(value, type(table[last])):
        raise ConfigError(f"{where}: `{dotted}` expects {type(table[last]).__name__}")
    table[last] = value


def _parse_value(raw: str) -> Any:
    try:
        return tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        return raw  # plain strings do not need quotes on the command line


def _type_ok(value: Any, expected: Any) -> bool:
    origin = typing.get_origin(expected)
    if origin in (types.UnionType, typing.Union):
        return any(_type_ok(value, arg) for arg in typing.get_args(expected))
    if expected is type(None):
        return value is None
    if expected is bool:
        return isinstance(value, bool)
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected is list or origin is list:
        return isinstance(value, list)
    if expected is dict or origin is dict:
        return isinstance(value, dict)
    return isinstance(value, expected)


def _type_name(expected: Any) -> str:
    args = typing.get_args(expected)
    if args:
        return " or ".join(a.__name__ for a in args if a is not type(None))
    return getattr(expected, "__name__", str(expected))


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------


def validate(cfg: Config) -> None:
    """Check cross-field rules. Raises ConfigError with a clear message on the first problem."""
    where = cfg.source or "config"
    if cfg.run.seed is None:
        raise ConfigError(f"{where}: run.seed is required (it makes runs reproducible)")
    for (section, key), allowed in CHOICES.items():
        value = getattr(getattr(cfg, section), key)
        if value not in allowed:
            raise ConfigError(
                f"{where}: `{section}.{key}` must be one of {sorted(allowed)}, got {value!r}"
            )
    _validate_mixture(cfg, where)
    _validate_heads(cfg.model, where)
    _validate_reused(cfg, where)
    if cfg.precision.dtype == "fp8" and cfg.run.tier not in ("pro", "custom"):
        raise ConfigError(
            f"{where}: precision.dtype = 'fp8' needs run.tier 'pro' or 'custom' "
            f"(and an FP8-capable GPU), got tier {cfg.run.tier!r}"
        )


def _validate_mixture(cfg: Config, where: str) -> None:
    mixture = cfg.data.mixture
    if not mixture:
        return
    for entry in mixture:
        if not isinstance(entry, dict) or set(entry) != {"card", "weight"}:
            raise ConfigError(f"{where}: each data.mixture entry needs exactly `card` and `weight`")
    total = sum(entry["weight"] for entry in mixture)
    if abs(total - 1.0) > 1e-6:
        raise ConfigError(f"{where}: data.mixture weights must sum to 1.0 ± 1e-6, got {total}")


def _validate_heads(model: ModelConfig, where: str) -> None:
    if model.n_heads <= 0 or model.d_model % model.n_heads != 0:
        raise ConfigError(
            f"{where}: model.d_model ({model.d_model}) must be divisible by "
            f"model.n_heads ({model.n_heads})"
        )
    kv = model.n_kv_heads
    if kv is not None and (kv <= 0 or model.n_heads % kv != 0):
        raise ConfigError(
            f"{where}: model.n_heads ({model.n_heads}) must be divisible by model.n_kv_heads ({kv})"
        )


def _registered_components() -> set[str]:
    with open(COMPONENTS_PATH, "rb") as f:
        return set(tomllib.load(f))


def _validate_reused(cfg: Config, where: str) -> None:
    from_scratch = cfg.run.from_scratch or Path(where).stem == "all_from_scratch"
    registered = None
    for section, key in REUSABLE_FIELDS:
        value = getattr(getattr(cfg, section), key)
        if not (isinstance(value, str) and value.startswith("reused:")):
            continue
        if from_scratch:
            raise ConfigError(
                f"{where}: `{section}.{key} = {value!r}` is not allowed: this config trains "
                "everything from scratch (use a `scratch:...` component instead)"
            )
        registered = registered if registered is not None else _registered_components()
        component = value.split(":", 1)[1]
        if component not in registered:
            raise ConfigError(
                f"{where}: `{section}.{key}` reuses {component!r}, which is not registered in "
                f"omni/components.toml{_suggest(component, registered)}"
            )
