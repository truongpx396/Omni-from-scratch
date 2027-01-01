# GENERATED from chapters/ch10_distributed/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch10_distributed (see its README for the explanation)."""

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from omni.train.distributed.ddp import broadcast_parameters


def device_mesh(world):
    """A one-dimensional mesh of all ranks: on GPUs with nccl, on the CPU with gloo.

    Ask the backend, not torch.cuda: simulated ranks (gloo) on a machine with a GPU still hold CPU
    tensors, and a GPU mesh over them crashes.
    """
    from torch.distributed.device_mesh import init_device_mesh
    return init_device_mesh("cuda" if dist.get_backend() == "nccl" else "cpu", (world,))


def fully_sharded(model, mesh=None):
    """Shard each block, then the rest of the model, across all ranks (FSDP2)."""
    from torch.distributed.fsdp import fully_shard
    broadcast_parameters(model)  # every rank shards the same starting weights
    mesh = mesh or device_mesh(dist.get_world_size())
    for block in getattr(model, "blocks", []):
        fully_shard(block, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def full(t):
    """The whole tensor behind a DTensor shard (a collective), or t itself."""
    return t.full_tensor() if isinstance(t, DTensor) else t


def gather_on_save(model):
    """Make model.state_dict() return full tensors; tied weights stay shared."""

    def hook(module, state_dict, prefix, local_metadata):
        """Replace shards with full tensors, in place."""
        gathered = {}
        for name, value in list(state_dict.items()):
            key = (value.to_local() if isinstance(value, DTensor) else value).data_ptr()
            if key not in gathered:
                gathered[key] = full(value).detach().cpu()
            state_dict[name] = gathered[key]

    model.register_state_dict_post_hook(hook)
    return model


def gather_optimizer_on_save(optimizer):
    """Make optimizer.state_dict() return full tensors (such as AdamW's moments)."""

    def hook(opt, state_dict):
        """Replace sharded optimizer state with full tensors."""
        for per_param in state_dict["state"].values():
            for name, value in list(per_param.items()):
                if torch.is_tensor(value):
                    per_param[name] = full(value).cpu()
        return state_dict

    optimizer.register_state_dict_post_hook(hook)
    return optimizer


def fsdp_round_trip(rank, world, folder):
    """(saved weights equal the sharded model's, share of the weights this rank holds)."""
    from omni.core.checkpoint import load_checkpoint, save_checkpoint
    from omni.nn.modern.model import ModernConfig, ModernGPT

    config = ModernConfig(vocab_size=64, seq_len=16, d_model=32, n_layers=2, n_heads=4)
    torch.manual_seed(0)
    model = gather_on_save(fully_sharded(ModernGPT(config)))
    optimizer = gather_optimizer_on_save(torch.optim.AdamW(model.parameters(), lr=1e-3))
    ids = torch.randint(0, 64, (2, 8))
    model(ids, ids)[1].backward()
    optimizer.step()
    save_checkpoint(f"{folder}/rank{rank}", model, optimizer, step=1)  # every rank: a collective
    plain = ModernGPT(config)
    load_checkpoint(f"{folder}/rank{rank}", plain, restore_rng=False)
    now = model.state_dict()
    same = all(torch.equal(plain.state_dict()[k], v) for k, v in now.items())
    held = sum(p.to_local().numel() for p in model.parameters())
    return same, held / sum(p.numel() for p in model.parameters())
