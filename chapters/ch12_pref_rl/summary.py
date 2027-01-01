"""GENERATED from chapters/ch12_pref_rl/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Run GRPO from a config; report greedy and sampled math accuracy before and after."""
    import argparse

    import torch

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE
    from omni.eval.tasks import gsm8k_mini
    from omni.train.grpo import train_grpo
    from omni.train.rollout import pass_rate
    from omni.train.sft import load_base

    parser = argparse.ArgumentParser(description="Chapter 12: preferences and RL")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    items = gsm8k_mini.eval_items(200)

    def accuracy(model, tok):
        """(greedy, sampled) accuracy on the 200 held-out problems."""
        gen = torch.Generator().manual_seed(0)
        return (pass_rate(model, tok, items, gsm8k_mini.score),
                pass_rate(model, tok, items, gsm8k_mini.score, 1.0, generator=gen))

    before = accuracy(*load_base(cfg, args.device))
    model, tok, rollouts, _ = train_grpo(cfg, resume=resolve_resume(args.resume, cfg),
                                          device=args.device)
    after = accuracy(model.policy, tok)
    print(f"greedy accuracy {before[0]:.0%} -> {after[0]:.0%}; "
          f"sampled accuracy {before[1]:.0%} -> {after[1]:.0%}")


if __name__ == "__main__":
    main()
