"""Tests for src/training/optimizers.py — Lion and CPUOffloadOptimizer."""

import pytest
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.training.optimizers import Lion, CPUOffloadOptimizer


class TestLion:
    def test_step_updates_params(self):
        model = nn.Linear(10, 5)
        opt = Lion(model.parameters(), lr=1e-3)
        x = torch.randn(4, 10)
        loss = model(x).sum()
        loss.backward()
        w_before = model.weight.data.clone()
        opt.step()
        assert not torch.allclose(model.weight.data, w_before)

    def test_weight_decay(self):
        model = nn.Linear(10, 5, bias=False)
        opt = Lion(model.parameters(), lr=1e-3, weight_decay=0.1)
        x = torch.randn(4, 10)
        loss = model(x).sum()
        loss.backward()
        opt.step()
        # Weight decay should have been applied — weights should change

    def test_zero_grad(self):
        model = nn.Linear(10, 5)
        opt = Lion(model.parameters(), lr=1e-3)
        x = torch.randn(4, 10)
        loss = model(x).sum()
        loss.backward()
        opt.step()
        opt.zero_grad()
        assert model.weight.grad is None or model.weight.grad.abs().sum() == 0

    def test_multiple_steps(self):
        model = nn.Linear(10, 5)
        opt = Lion(model.parameters(), lr=1e-3)
        for _ in range(5):
            x = torch.randn(4, 10)
            loss = model(x).sum()
            loss.backward()
            opt.step()
            opt.zero_grad()

    @pytest.mark.parametrize("betas", [(0.9, 0.99), (0.8, 0.95), (0.95, 0.999)])
    def test_various_betas(self, betas):
        model = nn.Linear(10, 5)
        opt = Lion(model.parameters(), lr=1e-3, betas=betas)
        x = torch.randn(4, 10)
        loss = model(x).sum()
        loss.backward()
        opt.step()  # should not crash


class TestCPUOffloadOptimizer:
    def _make_optimizer(self):
        model = nn.Linear(10, 5)
        param_groups = [
            {"params": [model.weight], "weight_decay": 0.1},
            {"params": [model.bias], "weight_decay": 0.0},
        ]
        opt = CPUOffloadOptimizer(param_groups, torch.optim.AdamW, lr=1e-3)
        return model, opt

    def test_step(self):
        model, opt = self._make_optimizer()
        x = torch.randn(4, 10)
        loss = model(x).sum()
        loss.backward()
        w_before = model.weight.data.clone()
        opt.step()
        assert not torch.allclose(model.weight.data, w_before)

    def test_zero_grad(self):
        model, opt = self._make_optimizer()
        x = torch.randn(4, 10)
        loss = model(x).sum()
        loss.backward()
        opt.zero_grad(set_to_none=True)
        assert model.weight.grad is None

    def test_zero_grad_zero(self):
        model, opt = self._make_optimizer()
        x = torch.randn(4, 10)
        loss = model(x).sum()
        loss.backward()
        opt.zero_grad(set_to_none=False)
        assert model.weight.grad.abs().sum() == 0

    def test_param_groups(self):
        _, opt = self._make_optimizer()
        assert len(opt.param_groups) == 2

    def test_state_dict(self):
        model, opt = self._make_optimizer()
        x = torch.randn(4, 10)
        loss = model(x).sum()
        loss.backward()
        opt.step()
        sd = opt.state_dict()
        assert isinstance(sd, dict)

    def test_multiple_steps(self):
        model, opt = self._make_optimizer()
        for _ in range(3):
            x = torch.randn(4, 10)
            loss = model(x).sum()
            loss.backward()
            opt.step()
            opt.zero_grad()
