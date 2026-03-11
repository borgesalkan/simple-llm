"""Dataset and DataLoader for token-level language modeling."""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler


class TokenDataset(Dataset):
    """Loads pre-tokenized data from a .npy file and serves fixed-length chunks."""

    def __init__(self, data_path: str, block_size: int):
        self.data = np.load(data_path).astype(np.int64)
        self.block_size = block_size

    def __len__(self):
        return (len(self.data) - 1) // self.block_size

    def __getitem__(self, idx):
        start = idx * self.block_size
        chunk = self.data[start : start + self.block_size + 1]
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


class CachedTokenDataset(Dataset):
    """Pre-computes all chunks as tensors in RAM for faster data loading.

    Trades memory for speed: after construction, all indexing is pure tensor lookup.
    """

    def __init__(self, data_path: str, block_size: int):
        data = np.load(data_path).astype(np.int64)
        n = (len(data) - 1) // block_size

        self.x_chunks = []
        self.y_chunks = []
        for idx in range(n):
            start = idx * block_size
            chunk = data[start : start + block_size + 1]
            self.x_chunks.append(torch.from_numpy(chunk[:-1].copy()))
            self.y_chunks.append(torch.from_numpy(chunk[1:].copy()))

    def __len__(self):
        return len(self.x_chunks)

    def __getitem__(self, idx):
        return self.x_chunks[idx], self.y_chunks[idx]


class DynamicBatchDataset(Dataset):
    """Returns individual stories (variable length) for dynamic batching.

    Splits the flat token array at EOS tokens to recover individual stories,
    each capped at block_size. Sorted by length for efficient batching.
    """

    EOS_ID = 3  # <eos> token ID from our tokenizer

    def __init__(self, data_path: str, block_size: int):
        data = np.load(data_path).astype(np.int64)
        self.block_size = block_size

        # Split at EOS tokens to recover individual stories
        eos_indices = np.where(data == self.EOS_ID)[0]
        self.stories = []
        prev = 0
        for eos_idx in eos_indices:
            story = data[prev : eos_idx + 1]  # include EOS
            if len(story) > 2:  # skip trivially short stories
                if len(story) > block_size + 1:
                    story = story[: block_size + 1]
                self.stories.append(story)
            prev = eos_idx + 1

        # Sort by length for efficient batching
        self.stories.sort(key=lambda s: len(s))
        self.lengths = [len(s) - 1 for s in self.stories]  # -1 because x = story[:-1]

    def __len__(self):
        return len(self.stories)

    def __getitem__(self, idx):
        story = self.stories[idx]
        x = torch.from_numpy(story[:-1].copy())
        y = torch.from_numpy(story[1:].copy())
        return x, y


class BucketSampler(Sampler):
    """Groups sequences by length into batches, then shuffles batch order.

    Within each batch, sequences have similar lengths (minimal padding).
    Batch order is randomized each epoch.
    """

    def __init__(self, lengths, batch_size, shuffle=True):
        self.batch_size = batch_size
        self.shuffle = shuffle
        # Sort indices by length
        self.sorted_indices = sorted(range(len(lengths)), key=lambda i: lengths[i])

    def __iter__(self):
        # Create batches of similar-length sequences
        batches = []
        for i in range(0, len(self.sorted_indices), self.batch_size):
            batches.append(self.sorted_indices[i : i + self.batch_size])

        if self.shuffle:
            import random
            random.shuffle(batches)

        for batch in batches:
            yield from batch

    def __len__(self):
        return len(self.sorted_indices)


def _dynamic_collate(batch, pad_id=0):
    """Collate variable-length sequences with right-padding."""
    xs, ys = zip(*batch)
    max_len = max(x.size(0) for x in xs)

    padded_x = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
    padded_y = torch.full((len(ys), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros(len(xs), max_len, dtype=torch.bool)

    for i, (x, y) in enumerate(zip(xs, ys)):
        padded_x[i, : x.size(0)] = x
        padded_y[i, : y.size(0)] = y
        mask[i, : x.size(0)] = True

    return padded_x, padded_y, mask


def create_dataloader(data_path: str, block_size: int, batch_size: int,
                      shuffle: bool = True, num_workers: int = 0,
                      dynamic_batching: bool = False, dataset_caching: bool = False):
    """Create a DataLoader from a .npy token file.

    Args:
        dynamic_batching: Use variable-length stories with padding instead of fixed chunks.
        dataset_caching: Pre-compute all chunks as tensors in RAM.
    """
    if dynamic_batching:
        dataset = DynamicBatchDataset(data_path, block_size)
        sampler = BucketSampler(dataset.lengths, batch_size, shuffle=shuffle)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=_dynamic_collate,
            drop_last=False,
        )
    elif dataset_caching:
        dataset = CachedTokenDataset(data_path, block_size)
    else:
        dataset = TokenDataset(data_path, block_size)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
