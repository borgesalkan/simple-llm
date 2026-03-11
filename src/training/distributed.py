"""Distributed training utilities for DDP over Gloo backend.

Supports multi-node training over LAN via torchrun.
Note: MPS is NOT supported by DDP. Distributed mode uses CPU only.
"""

import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler


def setup_distributed():
    """Initialize distributed process group from torchrun environment.

    Returns (rank, world_size) or (0, 1) if not in distributed mode.
    """
    if not is_distributed_env():
        return 0, 1

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    # Gloo backend works on CPU (MPS not supported by DDP)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    print(f"[Rank {rank}/{world_size}] Distributed initialized (local_rank={local_rank})")
    return rank, world_size


def cleanup_distributed():
    """Destroy the distributed process group."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_distributed_env():
    """Check if we're running inside torchrun."""
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def wrap_model_ddp(model, rank=0):
    """Wrap model in DDP for distributed training.

    Forces CPU since MPS is not supported by DDP.
    """
    model = model.cpu()
    return DDP(model, find_unused_parameters=False)


def get_distributed_sampler(dataset, rank, world_size, shuffle=True):
    """Create a DistributedSampler for sharding data across ranks."""
    return DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=shuffle
    )


def is_main_rank(rank=None):
    """Check if this is the main (rank 0) process."""
    if rank is not None:
        return rank == 0
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def broadcast_object(obj, src=0):
    """Broadcast a Python object from src rank to all others."""
    if not dist.is_initialized():
        return obj
    obj_list = [obj]
    dist.broadcast_object_list(obj_list, src=src)
    return obj_list[0]
