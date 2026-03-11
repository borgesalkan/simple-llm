"""Tests for src/evaluation/metrics.py and src/evaluation/generate.py."""

import pytest
import torch
import numpy as np
import os

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.model_config import ModelConfig
from src.model.transformer import GPT
from src.evaluation.metrics import evaluate_all, evaluate_perplexity, evaluate_accuracy


@pytest.fixture
def tiny_model():
    config = ModelConfig(
        vocab_size=100, d_model=32, n_layers=2, n_head=4,
        block_size=16, dropout=0.0,
    )
    return GPT(config)


@pytest.fixture
def tmp_eval_data(tmp_path):
    """Create a small .npy file for evaluation tests."""
    data = np.random.randint(0, 100, size=500, dtype=np.int64)
    path = str(tmp_path / "eval.npy")
    np.save(path, data)
    return path


class TestEvaluateAll:
    def test_returns_three_values(self, tiny_model, tmp_eval_data):
        avg_loss, ppl, acc = evaluate_all(
            tiny_model, tmp_eval_data, block_size=16, batch_size=4, device="cpu",
        )
        assert isinstance(avg_loss, float)
        assert isinstance(ppl, float)
        assert isinstance(acc, float)

    def test_loss_positive(self, tiny_model, tmp_eval_data):
        avg_loss, _, _ = evaluate_all(
            tiny_model, tmp_eval_data, block_size=16, batch_size=4, device="cpu",
        )
        assert avg_loss > 0

    def test_perplexity_above_one(self, tiny_model, tmp_eval_data):
        _, ppl, _ = evaluate_all(
            tiny_model, tmp_eval_data, block_size=16, batch_size=4, device="cpu",
        )
        assert ppl >= 1.0

    def test_accuracy_between_0_and_1(self, tiny_model, tmp_eval_data):
        _, _, acc = evaluate_all(
            tiny_model, tmp_eval_data, block_size=16, batch_size=4, device="cpu",
        )
        assert 0.0 <= acc <= 1.0

    def test_max_batches(self, tiny_model, tmp_eval_data):
        avg_loss, _, _ = evaluate_all(
            tiny_model, tmp_eval_data, block_size=16, batch_size=4, device="cpu",
            max_batches=2,
        )
        assert avg_loss > 0

    @pytest.mark.parametrize("batch_size", [2, 4, 8])
    def test_various_batch_sizes(self, tiny_model, tmp_eval_data, batch_size):
        avg_loss, ppl, acc = evaluate_all(
            tiny_model, tmp_eval_data, block_size=16, batch_size=batch_size, device="cpu",
        )
        assert avg_loss > 0


class TestLegacyWrappers:
    def test_evaluate_perplexity(self, tiny_model, tmp_eval_data):
        avg_loss, ppl = evaluate_perplexity(
            tiny_model, tmp_eval_data, block_size=16, batch_size=4, device="cpu",
        )
        assert avg_loss > 0
        assert ppl >= 1.0

    def test_evaluate_accuracy(self, tiny_model, tmp_eval_data):
        acc = evaluate_accuracy(
            tiny_model, tmp_eval_data, block_size=16, batch_size=4, device="cpu",
        )
        assert 0.0 <= acc <= 1.0
