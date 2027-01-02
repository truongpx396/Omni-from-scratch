"""Save and resume training: model, optimizer, scheduler, step, and random-number states.

A checkpoint is a folder:

| File | Contents |
|---|---|
| `model.safetensors` | model weights (tied weights handled) |
| `state.safetensors` | optimizer tensors and random-number-generator tensors |
| `state.json` | step, optimizer settings, scheduler state, Python/NumPy RNG states, extras |
| `config.resolved.toml` | the exact config that produced it (when given) |

No pickle files are written, so loading a checkpoint never runs arbitrary code.

Saving is atomic: files go to `<name>.tmp`, then replace the old folder in two renames. A run
killed while saving leaves the previous checkpoint intact (as `<name>` or, between the two renames,
`<name>.old`, which `load_checkpoint` and `find_checkpoint` also accept). Other files in the old
folder, such as a copied `tokenizer.json`, are carried over.
"""

import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, load_model, save_file, save_model

from omni.core.config import Config, save_resolved

FORMAT_VERSION = 1


def save_checkpoint(
    directory: str | Path,
    model: torch.nn.Module,
    optimizer=None,
    scheduler=None,
    step: int = 0,
    config: Config | None = None,
    extra: dict | None = None,
) -> Path:
    """Write a resumable checkpoint folder atomically and return its path."""
    final = Path(directory)
    directory = final.with_name(final.name + ".tmp")
    shutil.rmtree(directory, ignore_errors=True)  # left over from a save that was interrupted
    directory.mkdir(parents=True)
    save_model(model, str(directory / "model.safetensors"))

    tensors: dict[str, torch.Tensor] = {"rng.torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        for i, state in enumerate(torch.cuda.get_rng_state_all()):
            tensors[f"rng.cuda.{i}"] = state
    meta = {
        "format": FORMAT_VERSION,
        "step": step,
        "extra": extra or {},
        "rng": {"python": _py_state(), "numpy": _np_state()},
    }
    if optimizer is not None:
        meta["optimizer"] = _split_optimizer(optimizer.state_dict(), tensors)
    if scheduler is not None:
        meta["scheduler"] = scheduler.state_dict()
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(directory / "state.safetensors"))
    (directory / "state.json").write_text(json.dumps(meta), encoding="utf-8")
    if config is not None:
        save_resolved(config, directory)
    _swap_in(directory, final)
    return final


def _swap_in(new: Path, final: Path) -> None:
    """Replace `final` with the folder `new`, keeping extra files and never losing both."""
    old = final.with_name(final.name + ".old")
    if final.exists():
        for f in final.iterdir():
            if f.is_file() and not (new / f.name).exists():
                shutil.copy2(f, new / f.name)
        shutil.rmtree(old, ignore_errors=True)
        final.rename(old)
    new.rename(final)
    shutil.rmtree(old, ignore_errors=True)


def find_checkpoint(directory: str | Path) -> Path | None:
    """The usable checkpoint at `directory` (or its `.old` twin), or None if there is none."""
    directory = Path(directory)
    for candidate in (directory, directory.with_name(directory.name + ".old")):
        if (candidate / "state.json").exists() and (candidate / "model.safetensors").exists():
            return candidate
    return None


def resolve_resume(resume: str | None, cfg) -> str | None:
    """`auto` -> this run's last checkpoint if there is one (else None); anything else unchanged.

    `omni train --resume` and every chapter's `summary.py --resume` use it.
    """
    from omni.core.errors import ConfigError

    if resume != "auto":
        return resume
    if not cfg.run.name:
        raise ConfigError("--resume auto needs run.name, so it knows which run to continue")
    found = find_checkpoint(Path(cfg.run.out_dir) / cfg.run.name / "checkpoints" / "last")
    print(f"resume: {found or 'no checkpoint yet, starting fresh'}")
    return str(found) if found else None


def load_checkpoint(
    directory: str | Path,
    model: torch.nn.Module,
    optimizer=None,
    scheduler=None,
    restore_rng: bool = True,
    device: str = "cpu",
) -> dict:
    """Load a checkpoint into existing objects. Returns {'step': ..., 'extra': ...}."""
    directory = find_checkpoint(directory) or Path(directory)
    load_model(model, str(directory / "model.safetensors"), strict=True, device=device)
    meta = json.loads((directory / "state.json").read_text(encoding="utf-8"))
    state = directory / "state.safetensors"  # optimizer and RNG tensors; may be left unpublished
    tensors = load_file(str(state), device="cpu") if state.exists() else {}
    if optimizer is not None and "optimizer" in meta:
        if not tensors:
            raise FileNotFoundError(
                f"{directory} has weights but no optimizer state (state.safetensors), so training "
                "cannot resume from it. Start from it with train.init_from instead."
            )
        optimizer.load_state_dict(_join_optimizer(meta["optimizer"], tensors))
    if scheduler is not None and "scheduler" in meta:
        scheduler.load_state_dict(meta["scheduler"])
    if restore_rng and tensors:
        torch.set_rng_state(tensors["rng.torch_cpu"])
        cuda_states = [tensors[k] for k in sorted(tensors) if k.startswith("rng.cuda.")]
        if cuda_states and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_states)
        _set_py_state(meta["rng"]["python"])
        _set_np_state(meta["rng"]["numpy"])
    return {"step": meta["step"], "extra": meta["extra"]}


def _split_optimizer(state_dict: dict, tensors: dict) -> dict:
    """Move optimizer tensors into `tensors`; return the JSON-friendly rest."""
    rest = {"param_groups": state_dict["param_groups"], "state": {}}
    for idx, param_state in state_dict["state"].items():
        rest["state"][str(idx)] = {}
        for key, value in param_state.items():
            if torch.is_tensor(value):
                tensors[f"optim.{idx}.{key}"] = value.detach().cpu()
            else:
                rest["state"][str(idx)][key] = value
    return rest


def _join_optimizer(rest: dict, tensors: dict) -> dict:
    """Rebuild a torch optimizer state_dict from the JSON part and the saved tensors."""
    state: dict[int, dict] = {int(i): dict(values) for i, values in rest["state"].items()}
    for name, value in tensors.items():
        if name.startswith("optim."):
            _, idx, key = name.split(".", 2)
            state.setdefault(int(idx), {})[key] = value
    return {"state": state, "param_groups": rest["param_groups"]}


def _py_state() -> list:
    version, internal, gauss = random.getstate()
    return [version, list(internal), gauss]


def _set_py_state(state: list) -> None:
    random.setstate((state[0], tuple(state[1]), state[2]))


def _np_state() -> list:
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return [name, keys.tolist(), int(pos), int(has_gauss), float(cached)]


def _set_np_state(state: list) -> None:
    name, keys, pos, has_gauss, cached = state
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
