"""Run logging: every metric to `runs/<run_id>/log.jsonl`, plus a short console line.

Usage::

    log = RunLogger(make_run_dir(cfg), every_steps=cfg.log.every_steps)
    log.log(step, loss=2.31, lr=3e-4)
    log.close()
"""

import json
import time
from datetime import datetime
from pathlib import Path

from omni.core.config import Config


def make_run_dir(cfg: Config) -> Path:
    """Create runs/<name> (or runs/<stage>-<YYYYMMDD-HHMMSS>) and return it."""
    name = cfg.run.name or f"{cfg.train.stage}-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = Path(cfg.run.out_dir) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


class RunLogger:
    """Append metrics as JSON lines; print a concise line every `every_steps` steps."""

    def __init__(
        self,
        run_dir: str | Path,
        every_steps: int = 10,
        backend: str = "jsonl",
        console: bool = True,
        project: str = "omni-from-scratch",
    ):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.every_steps = max(1, every_steps)
        self.console = console
        self._file = open(self.run_dir / "log.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        self._start = time.perf_counter()
        self._wandb = None
        if backend == "wandb":
            import wandb  # imported only when asked for: it is an optional dependency

            self._wandb = wandb.init(project=project, name=self.run_dir.name, dir=str(run_dir))

    def log(self, step: int, **metrics: float) -> None:
        """Record one step of metrics."""
        record = {"step": step, "time_s": round(time.perf_counter() - self._start, 3), **metrics}
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)
        if self.console and step % self.every_steps == 0:
            parts = " | ".join(f"{k} {_fmt(v)}" for k, v in metrics.items())
            print(f"step {step:>6} | {parts}", flush=True)

    def close(self) -> None:
        """Flush and close the log file (and the wandb run, if any)."""
        self._file.close()
        if self._wandb is not None:
            self._wandb.finish()


def _fmt(value: float) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)
