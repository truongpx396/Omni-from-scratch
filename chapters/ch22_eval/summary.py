"""GENERATED from chapters/ch22_eval/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Evaluate a checkpoint on every task that fits it; print and save the report."""
    import argparse

    from omni.eval.harness import load_bundle, run_tasks
    from omni.eval.report import markdown_table, write_reports

    parser = argparse.ArgumentParser(description="Chapter 22: evaluation")
    parser.add_argument("--ckpt", required=True, help="a checkpoint folder")
    parser.add_argument("--tasks", default=None, help="comma-separated task names (default: all)")
    parser.add_argument("--n", type=int, default=None, help="items per task (default: each task's)")
    parser.add_argument("--out", default=None, help="folder for eval.json and report.md")
    args = parser.parse_args(argv)
    bundle = load_bundle(args.ckpt)
    results = run_tasks(bundle, args.tasks.split(",") if args.tasks else None, args.n)
    write_reports(results, args.out or f"{args.ckpt}/../../eval")
    print(f"{bundle.kind} model {args.ckpt}\n{markdown_table(results)}")


if __name__ == "__main__":
    main()
