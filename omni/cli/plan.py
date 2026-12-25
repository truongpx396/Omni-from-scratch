"""`omni plan --gpu NAME (--hours H | --usd D)`: turn a compute budget into a training plan.

The plan uses Chapter 09's planner: compute from the device's peak speed and a realistic
utilization, split into parameters and tokens by the compute-optimal rule (about 20 tokens per
parameter), and a model shape. It is a starting point; measure real speed with `omni bench`.
"""

from omni.core.estimate import HARDWARE


def add_arguments(parser) -> None:
    """Register `omni plan` arguments."""
    parser.add_argument(
        "--gpu",
        default="rtx4090-24gb",
        choices=sorted(HARDWARE),
        help="device type (see docs/hardware-and-cost.md)",
    )
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--hours", type=float, help="hours on one device")
    budget.add_argument("--usd", type=float, help="budget in US dollars")
    parser.add_argument(
        "--tokens-per-param",
        type=float,
        default=20.0,
        help="training tokens per parameter (compute-optimal: about 20)",
    )
    parser.add_argument(
        "--mfu", type=float, help="share of peak speed you reach (default: typical)"
    )


def run(args) -> int:
    """Print the plan."""
    from omni.scaling.planner import plan

    p = plan(
        args.gpu,
        hours=args.hours,
        usd=args.usd,
        tokens_per_param=args.tokens_per_param,
        mfu=args.mfu,
    )
    print(f"device        {p['hardware']}")
    print(f"time, cost    {p['hours']:.1f} h, ${p['cost_usd']:.2f}")
    print(f"compute       {p['compute']:.2e} FLOPs")
    print(
        f"model         {p['params'] / 1e6:,.0f}M parameters ({p['n_layers']} layers x "
        f"d_model {p['d_model']})"
    )
    print(f"data          {p['tokens'] / 1e9:,.2f}B tokens")
    print(f"memory        about {p['memory_gb']:.1f} GB for weights, gradients and AdamW")
    return 0
