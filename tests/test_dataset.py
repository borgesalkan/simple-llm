"""Tests for src/data/dataset.py — dataset classes and dataloaders."""

import pytest
import numpy as np
import torch
import tempfile
import os

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.dataset import (
    TokenDataset, CachedTokenDataset, DynamicBatchDataset,
    BucketSampler, _dynamic_collate, create_dataloader,
)


@pytest.fixture
def tmp_npy(tmp_path):
    """Create a temporary .npy file with fake token data."""
    data = np.arange(1000, dtype=np.int64)
    path = str(tmp_path / "tokens.npy")
    np.save(path, data)
    return path


@pytest.fixture
def tmp_npy_with_eos(tmp_path):
    """Create a .npy file with EOS tokens (id=3) for dynamic batching tests."""
    # Create data with EOS tokens every ~20 tokens
    data = np.random.randint(4, 100, size=500, dtype=np.int64)
    for i in range(19, 500, 20):
        data[i] = 3  # EOS
    path = str(tmp_path / "tokens_eos.npy")
    np.save(path, data)
    return path


class TestTokenDataset:
    def test_length(self, tmp_npy):
        ds = TokenDataset(tmp_npy, block_size=64)
        assert len(ds) == (1000 - 1) // 64

    def test_getitem_shapes(self, tmp_npy):
        ds = TokenDataset(tmp_npy, block_size=64)
        x, y = ds[0]
        assert x.shape == (64,)
        assert y.shape == (64,)

    def test_xy_offset(self, tmp_npy):
        """y should be x shifted by 1."""
        ds = TokenDataset(tmp_npy, block_size=10)
        x, y = ds[0]
        assert torch.equal(x[1:], y[:-1])

    @pytest.mark.parametrize("block_size", [8, 32, 64, 128])
    def test_various_block_sizes(self, tmp_npy, block_size):
        ds = TokenDataset(tmp_npy, block_size=block_size)
        assert len(ds) > 0
        x, y = ds[0]
        assert x.shape == (block_size,)


class TestCachedTokenDataset:
    def test_length(self, tmp_npy):
        ds = CachedTokenDataset(tmp_npy, block_size=64)
        assert len(ds) == (1000 - 1) // 64

    def test_getitem_shapes(self, tmp_npy):
        ds = CachedTokenDataset(tmp_npy, block_size=64)
        x, y = ds[0]
        assert x.shape == (64,)
        assert y.shape == (64,)

    def test_same_as_token_dataset(self, tmp_npy):
        """CachedTokenDataset should return same data as TokenDataset."""
        ds1 = TokenDataset(tmp_npy, block_size=32)
        ds2 = CachedTokenDataset(tmp_npy, block_size=32)
        assert len(ds1) == len(ds2)
        for i in range(min(5, len(ds1))):
            x1, y1 = ds1[i]
            x2, y2 = ds2[i]
            assert torch.equal(x1, x2)
            assert torch.equal(y1, y2)


class TestDynamicBatchDataset:
    def test_creates_stories(self, tmp_npy_with_eos):
        ds = DynamicBatchDataset(tmp_npy_with_eos, block_size=64)
        assert len(ds) > 0

    def test_getitem(self, tmp_npy_with_eos):
        ds = DynamicBatchDataset(tmp_npy_with_eos, block_size=64)
        x, y = ds[0]
        assert x.dim() == 1
        assert y.dim() == 1
        assert x.shape == y.shape

    def test_sorted_by_length(self, tmp_npy_with_eos):
        ds = DynamicBatchDataset(tmp_npy_with_eos, block_size=64)
        for i in range(len(ds) - 1):
            assert ds.lengths[i] <= ds.lengths[i + 1]

    def test_capped_at_block_size(self, tmp_npy_with_eos):
        ds = DynamicBatchDataset(tmp_npy_with_eos, block_size=10)
        for i in range(len(ds)):
            x, y = ds[i]
            assert x.shape[0] <= 10


class TestBucketSampler:
    def test_length(self):
        lengths = [5, 10, 3, 8, 12, 7, 2, 15]
        sampler = BucketSampler(lengths, batch_size=3)
        assert len(sampler) == len(lengths)

    def test_all_indices_covered(self):
        lengths = list(range(20))
        sampler = BucketSampler(lengths, batch_size=4, shuffle=False)
        indices = list(sampler)
        assert sorted(indices) == list(range(20))

    def test_shuffle(self):
        lengths = list(range(100))
        s1 = list(BucketSampler(lengths, batch_size=10, shuffle=True))
        s2 = list(BucketSampler(lengths, batch_size=10, shuffle=True))
        # Very unlikely to be identical when shuffled
        # (could fail with extremely low probability)
        assert s1 != s2 or len(lengths) < 2


class TestDynamicCollate:
    def test_pads_correctly(self):
        batch = [
            (torch.tensor([1, 2, 3]), torch.tensor([2, 3, 4])),
            (torch.tensor([5, 6]), torch.tensor([6, 7])),
        ]
        px, py, mask = _dynamic_collate(batch)
        assert px.shape == (2, 3)
        assert py.shape == (2, 3)
        assert mask.shape == (2, 3)
        # Second sequence padded
        assert px[1, 2].item() == 0
        assert mask[1, 2].item() is False
        assert mask[0, 2].item() is True

    def test_single_item(self):
        batch = [(torch.tensor([1, 2]), torch.tensor([2, 3]))]
        px, py, mask = _dynamic_collate(batch)
        assert px.shape == (1, 2)
        assert mask.all()


class TestCreateDataloader:
    def test_basic(self, tmp_npy):
        loader = create_dataloader(tmp_npy, block_size=32, batch_size=4)
        batch = next(iter(loader))
        x, y = batch
        assert x.shape == (4, 32)
        assert y.shape == (4, 32)

    def test_cached(self, tmp_npy):
        loader = create_dataloader(tmp_npy, block_size=32, batch_size=4,
                                   dataset_caching=True)
        batch = next(iter(loader))
        x, y = batch
        assert x.shape == (4, 32)

    def test_dynamic_batching(self, tmp_npy_with_eos):
        loader = create_dataloader(tmp_npy_with_eos, block_size=32, batch_size=4,
                                   dynamic_batching=True)
        batch = next(iter(loader))
        x, y, mask = batch
        assert x.shape[0] == 4
        assert mask.shape == x.shape

    @pytest.mark.parametrize("shuffle", [True, False])
    def test_shuffle_param(self, tmp_npy, shuffle):
        loader = create_dataloader(tmp_npy, block_size=32, batch_size=4, shuffle=shuffle)
        assert len(loader) > 0
