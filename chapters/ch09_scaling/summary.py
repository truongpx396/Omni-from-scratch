"""GENERATED from chapters/ch09_scaling/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Run a scaling sweep (or read finished ones), fit a power law, and predict a bigger run."""
    import argparse
    from pathlib import Path

    from omni.bench.harness import prepare_data
    from omni.core.config import load_config
    from omni.core.device import DEVICE
    from omni.scaling.laws import fit_power_law, predict
    from omni.scaling.sweep import load_rows, plan_point, run_point, run_sweep, width_for_compute

    parser = argparse.ArgumentParser(description="Chapter 09: scaling laws")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--fit", nargs="*", help="sweep.jsonl files to fit instead of running")
    parser.add_argument("--predict", default=None, help="compute factor to predict, like 10x")
    parser.add_argument("--check", action="store_true", help="also train the predicted run")
    parser.add_argument("--fresh", action="store_true", help="ignore rows saved by earlier runs")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    data = prepare_data(cfg)
    out = Path(cfg.run.out_dir) / cfg.run.name / "sweep.jsonl"
    rows = load_rows(args.fit) if args.fit else run_sweep(cfg, data, out, args.device, args.fresh)
    fit = fit_power_law([r["compute"] for r in rows], [r["val_loss"] for r in rows])
    factor = float(args.predict.rstrip("x")) if args.predict else cfg.sweep.predict_factor
    width = width_for_compute(cfg, data, factor * rows[-1]["compute"])
    guess = float(predict(fit, plan_point(cfg, data, width)[2]["compute"]))
    print(f"fit {fit}; predicted loss of a {factor:g}x run (d_model {width}): {guess:.3f}")
    if args.check:
        measured = run_point(cfg, data, width, args.device, out.parent / "check")["val_loss"]
        print(f"measured {measured:.3f}, error {abs(guess - measured) / measured:.1%}")


if __name__ == "__main__":
    main()
