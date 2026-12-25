"""GENERATED from chapters/ch23_inference_serving/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Quantize a text or chat checkpoint to int8 and int4; report size, speed and score."""
    import argparse
    import copy

    from omni.eval.harness import load_bundle, run_task
    from omni.eval.latency import generation_latency
    from omni.infer.quant import model_bytes, quantize_model

    parser = argparse.ArgumentParser(description="Chapter 23: quantization")
    parser.add_argument("--ckpt", required=True, help="a text or chat checkpoint folder")
    parser.add_argument("--group", type=int, default=64, help="int4 group size")
    parser.add_argument("--n", type=int, default=60, help="instruction-following items")
    args = parser.parse_args(argv)
    bundle = load_bundle(args.ckpt)
    task = "ifeval-mini" if bundle.kind == "chat" else "core-mini"
    for mode in ("none", "int8", "int4"):
        q = copy.copy(bundle)
        if mode != "none":
            q.model = quantize_model(copy.deepcopy(bundle.model), mode, args.group)
        speed = generation_latency(q.model, list(range(1, 17)), new_tokens=16)["tokens_per_s"]
        score = next(iter(run_task(q, task, n=args.n)["scores"].values()))
        print(f"{mode:>5}: {model_bytes(q.model) / 2**20:5.2f} MB, {speed:6.0f} tokens/s, "
              f"{task} {score:.0%}")


if __name__ == "__main__":
    main()
