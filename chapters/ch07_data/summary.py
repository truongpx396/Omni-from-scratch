"""GENERATED from chapters/ch07_data/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Clean the documents in data.path; write clean.txt and report.json to the run folder."""
    import argparse
    import json

    from omni.core.config import load_config
    from omni.core.logging import make_run_dir
    from omni.data.pipeline.clean import clean_documents
    from omni.data.pipeline.download import iter_text_documents

    parser = argparse.ArgumentParser(description="Chapter 07: data at scale")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    docs = list(iter_text_documents(cfg.resolve(cfg.data.path)))
    clean, report = clean_documents(docs)
    out = make_run_dir(cfg)
    (out / "clean.txt").write_text("\n<|eos|>\n".join(clean) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    removed = report["documents_in"] - report["documents_out"]
    print(f"kept {report['documents_out']} of {report['documents_in']} documents "
          f"(removed {removed}): {report}")


if __name__ == "__main__":
    main()
