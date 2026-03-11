"""Evaluation metrics: perplexity and accuracy on the test set.

Supports single-pass evaluation (computing loss + accuracy in one forward pass)
and distributed evaluation (batch sharding across ranks with all-reduce).
"""

import math
import torch
import torch.distributed as dist
from tqdm import tqdm

from src.data.dataset import create_dataloader


@torch.no_grad()
def evaluate_all(model, data_path, block_size, batch_size, device,
                 max_batches=None, rank=0, world_size=1):
    """Compute loss, perplexity, and accuracy in a single pass.

    When world_size > 1, each rank processes a shard of the data
    and results are all-reduced across ranks.

    Returns: (avg_loss, perplexity, accuracy)
    """
    model.eval()
    loader = create_dataloader(data_path, block_size, batch_size, shuffle=False)

    total_loss = 0.0
    total_tokens = 0
    correct = 0

    batches = list(enumerate(loader))
    # In distributed mode, each rank processes its shard
    if world_size > 1:
        batches = [(i, b) for i, b in batches if i % world_size == rank]

    desc = "Evaluating" if rank == 0 else None
    iterator = tqdm(batches, desc=desc, disable=(rank != 0))

    for batch_idx, (x, y) in iterator:
        if max_batches is not None and batch_idx >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        logits, loss = model(x, y)
        n_tokens = y.numel()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens
        preds = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()

    # All-reduce across ranks
    if world_size > 1 and dist.is_initialized():
        stats = torch.tensor([total_loss, total_tokens, correct],
                             dtype=torch.float64, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_loss, total_tokens, correct = stats.tolist()

    if total_tokens == 0:
        return 0.0, 1.0, 0.0

    avg_loss = total_loss / total_tokens
    ppl = math.exp(min(avg_loss, 100))
    acc = correct / total_tokens
    return avg_loss, ppl, acc


# --- Legacy wrappers for backward compatibility ---

@torch.no_grad()
def evaluate_perplexity(model, data_path, block_size, batch_size, device, max_batches=None):
    """Compute perplexity (exp(avg cross-entropy loss)) on a dataset."""
    avg_loss, ppl, _ = evaluate_all(model, data_path, block_size, batch_size, device,
                                     max_batches=max_batches)
    return avg_loss, ppl


@torch.no_grad()
def evaluate_accuracy(model, data_path, block_size, batch_size, device, max_batches=None):
    """Compute next-token prediction accuracy on a dataset."""
    _, _, acc = evaluate_all(model, data_path, block_size, batch_size, device,
                              max_batches=max_batches)
    return acc
