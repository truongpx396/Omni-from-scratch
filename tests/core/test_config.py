"""Tests for omni.core.config (task T011)."""

from pathlib import Path

import pytest

from omni.core.config import config_sha, load_config, save_resolved
from omni.core.errors import ConfigError


def write(tmp_path: Path, name: str, text: str) -> Path:
    """Write a TOML file into tmp_path and return its path."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


BASE = """
[run]
seed = 1
[model]
d_model = 64
n_heads = 4
"""


def test_minimal_config_loads(tmp_path):
    cfg = load_config(write(tmp_path, "a.toml", BASE))
    assert cfg.run.seed == 1
    assert cfg.model.d_model == 64
    assert cfg.optim.lr == pytest.approx(3e-4)  # default


def test_unknown_key_suggests_close_match(tmp_path):
    path = write(tmp_path, "a.toml", BASE + "\n[optim]\nwarmup_step = 10\n")
    with pytest.raises(ConfigError, match="did you mean"):
        load_config(path)


def test_unknown_section_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="did you mean"):
        load_config(write(tmp_path, "a.toml", BASE + "\n[optimm]\nlr = 0.1\n"))


def test_extends_one_level(tmp_path):
    write(tmp_path, "base.toml", BASE + "\n[optim]\nlr = 0.01\nwarmup_steps = 5\n")
    child = write(tmp_path, "child.toml", 'extends = "base.toml"\n[optim]\nlr = 0.02\n')
    cfg = load_config(child)
    assert cfg.optim.lr == pytest.approx(0.02)  # child wins
    assert cfg.optim.warmup_steps == 5  # inherited


def test_extends_two_levels_is_an_error(tmp_path):
    write(tmp_path, "grand.toml", BASE)
    write(tmp_path, "parent.toml", 'extends = "grand.toml"\n')
    child = write(tmp_path, "child.toml", 'extends = "parent.toml"\n')
    with pytest.raises(ConfigError, match="one level"):
        load_config(child)


def test_overrides_are_type_checked(tmp_path):
    path = write(tmp_path, "a.toml", BASE)
    cfg = load_config(path, ["optim.lr=1e-3", "run.name=demo", "precision.compile=true"])
    assert cfg.optim.lr == pytest.approx(1e-3)
    assert cfg.run.name == "demo"
    assert cfg.precision.compile is True
    with pytest.raises(ConfigError, match="optim.lr"):
        load_config(path, ["optim.lr=fast"])
    with pytest.raises(ConfigError, match="did you mean"):
        load_config(path, ["optim.lrr=0.1"])
    with pytest.raises(ConfigError, match="section.key=value"):
        load_config(path, ["lr=0.1"])


def test_int_is_accepted_for_float_fields(tmp_path):
    cfg = load_config(write(tmp_path, "a.toml", BASE), ["optim.lr=1"])
    assert isinstance(cfg.optim.lr, float)


def test_mixture_weights_must_sum_to_one(tmp_path):
    ok = BASE + '\n[data]\nmixture = [{card = "a", weight = 0.25}, {card = "b", weight = 0.75}]\n'
    load_config(write(tmp_path, "ok.toml", ok))
    bad = BASE + '\n[data]\nmixture = [{card = "a", weight = 0.5}, {card = "b", weight = 0.6}]\n'
    with pytest.raises(ConfigError, match="sum to 1.0"):
        load_config(write(tmp_path, "bad.toml", bad))


def test_head_divisibility(tmp_path):
    with pytest.raises(ConfigError, match="d_model"):
        load_config(
            write(tmp_path, "a.toml", "[run]\nseed = 1\n[model]\nd_model = 10\nn_heads = 3\n")
        )
    gqa = "[run]\nseed = 1\n[model]\nd_model = 64\nn_heads = 8\nn_kv_heads = 3\n"
    with pytest.raises(ConfigError, match="n_kv_heads"):
        load_config(write(tmp_path, "b.toml", gqa))


def test_reused_components_must_be_registered(tmp_path):
    good = BASE + '\n[vision]\nencoder = "reused:vision_encoder"\n'
    assert load_config(write(tmp_path, "good.toml", good)).vision.encoder == "reused:vision_encoder"
    bad = BASE + '\n[vision]\nencoder = "reused:magic_encoder"\n'
    with pytest.raises(ConfigError, match="components.toml"):
        load_config(write(tmp_path, "bad.toml", bad))


def test_all_from_scratch_rejects_reused(tmp_path):
    text = BASE + '\n[talker]\ncodec = "reused:speech_codec"\n'
    with pytest.raises(ConfigError, match="from scratch"):
        load_config(write(tmp_path, "all_from_scratch.toml", text))
    flagged = text.replace("seed = 1", "seed = 1\nfrom_scratch = true")
    with pytest.raises(ConfigError, match="from scratch"):
        load_config(write(tmp_path, "other.toml", flagged))


def test_fp8_needs_pro_or_custom_tier(tmp_path):
    text = (
        BASE.replace("seed = 1", 'seed = 1\ntier = "baseline"') + '\n[precision]\ndtype = "fp8"\n'
    )
    with pytest.raises(ConfigError, match="fp8"):
        load_config(write(tmp_path, "a.toml", text))
    load_config(write(tmp_path, "b.toml", text.replace('"baseline"', '"pro"')))


def test_seed_is_required(tmp_path):
    with pytest.raises(ConfigError, match="run.seed"):
        load_config(write(tmp_path, "a.toml", "[model]\nd_model = 64\nn_heads = 4\n"))


def test_choices_are_enforced(tmp_path):
    with pytest.raises(ConfigError, match="tier"):
        load_config(write(tmp_path, "a.toml", BASE.replace("seed = 1", 'seed = 1\ntier = "huge"')))


def test_save_resolved_and_sha_are_stable(tmp_path):
    cfg = load_config(write(tmp_path, "a.toml", BASE))
    out = save_resolved(cfg, tmp_path / "run")
    assert out.name == "config.resolved.toml"
    again = load_config(out)
    assert config_sha(again) == config_sha(cfg)
    assert len(config_sha(cfg)) == 64
    changed = load_config(write(tmp_path, "b.toml", BASE), ["optim.lr=0.5"])
    assert config_sha(changed) != config_sha(cfg)


def test_pilot_smoke_config_loads():
    """The real pilot config must load (it is the first config in the repo)."""
    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "chapters/ch03_attention/configs/smoke.toml")
    assert cfg.model.d_model == 32


def test_resolve_paths_from_the_repository_root(tmp_path):
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    nested = tmp_path / "chapters" / "ch99" / "configs"
    nested.mkdir(parents=True)
    cfg = load_config(write(nested, "c.toml", BASE + '\n[data]\npath = "data/x.txt"\n'))
    assert cfg.resolve(cfg.data.path) == tmp_path / "data" / "x.txt"
    absolute = tmp_path / "elsewhere" / "file.txt"  # absolute on every OS (has a drive on Windows)
    assert cfg.resolve(str(absolute)) == absolute
