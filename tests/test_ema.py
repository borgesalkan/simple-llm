"""Tests for src/training/ema.py — Exponential Moving Average."""

import pytest
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.training.ema import EMA


@pytest.fixture
def model():
    return nn.Linear(10, 5)


class TestEMA:
    def test_init_copies_params(self, model):
        ema = EMA(model, decay=0.999)
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in ema.shadow
                assert torch.equal(ema.shadow[name], param.data)

    def test_update_moves_shadow(self, model):
        ema = EMA(model, decay=0.9)
        shadow_before = {k: v.clone() for k, v in ema.shadow.items()}

        # Simulate a param update
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p))

        ema.update()

        for name in shadow_before:
            assert not torch.equal(ema.shadow[name], shadow_before[name])

    def test_apply_and_restore(self, model):
        ema = EMA(model, decay=0.9)

        # Change model params
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 10)

        ema.update()

        # Save original params
        original_params = {name: p.data.clone() for name, p in model.named_parameters()}

        # Apply shadow
        ema.apply_shadow()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert torch.equal(param.data, ema.shadow[name])

        # Restore
        ema.restore()
        for name, param in model.named_parameters():
            assert torch.equal(param.data, original_params[name])

    def test_state_dict_roundtrip(self, model):
        ema = EMA(model, decay=0.999)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p))
        ema.update()

        sd = ema.state_dict()
        ema2 = EMA(model, decay=0.999)
        ema2.load_state_dict(sd)

        for name in ema.shadow:
            assert torch.equal(ema.shadow[name], ema2.shadow[name])

    @pytest.mark.parametrize("decay", [0.9, 0.99, 0.999, 0.9999])
    def test_various_decays(self, model, decay):
        ema = EMA(model, decay=decay)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
        ema.update()
        # Should not crash, shadow should have changed
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert not torch.equal(ema.shadow[name], param.data)

    def test_multiple_updates(self, model):
        ema = EMA(model, decay=0.9)
        for _ in range(10):
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(torch.randn_like(p) * 0.1)
            ema.update()
        # Shadow should be a smoothed version of params
