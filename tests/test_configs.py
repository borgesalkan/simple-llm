"""Tests for configs/model_config.py — config factory and CLI arg parsing."""

import pytest
import argparse

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.model_config import (
    ModelConfig, TrainingConfig, DataConfig,
    get_configs, add_experiment_args, args_to_overrides,
)


class TestModelConfig:
    def test_defaults(self):
        c = ModelConfig()
        assert c.vocab_size == 3000
        assert c.d_model == 256
        assert c.n_layers == 6
        assert c.n_head == 8
        assert c.block_size == 256
        assert c.dropout == 0.1
        assert c.bias is False
        assert c.attention_type == "standard"
        assert c.pos_emb_type == "learned"
        assert c.init_type == "gpt2"


class TestTrainingConfig:
    def test_defaults(self):
        c = TrainingConfig()
        assert c.batch_size == 64
        assert c.max_steps == 10_000
        assert c.learning_rate == 3e-4
        assert c.optimizer == "adamw"
        assert c.mixed_precision == "none"
        assert c.ema is False
        assert c.distributed is False


class TestDataConfig:
    def test_defaults(self):
        c = DataConfig()
        assert c.raw_dir == "data/raw"
        assert c.processed_dir == "data/processed"
        assert c.tokenizer_dir == "data/tokenizer"
        assert c.vocab_size == 3000
        assert c.dynamic_batching is False
        assert c.tokenizer_type == "bpe"


class TestGetConfigs:
    def test_default_mode(self):
        mc, tc, dc = get_configs()
        assert mc.d_model == 256
        assert tc.max_steps == 10_000
        assert dc.raw_dir == "data/raw"

    def test_test_mode(self):
        mc, tc, dc = get_configs(test=True)
        assert mc.d_model == 64
        assert mc.n_layers == 2
        assert mc.n_head == 4
        assert mc.block_size == 64
        assert tc.batch_size == 8
        assert tc.max_steps == 20
        assert tc.warmup_steps == 5
        assert tc.checkpoint_dir == "checkpoints-test"
        assert dc.raw_dir == "data/test-raw"
        assert dc.processed_dir == "data/test-processed"

    def test_target_mode(self):
        mc, tc, dc = get_configs(target="exp1")
        assert dc.raw_dir == "data/exp1-raw"
        assert dc.processed_dir == "data/exp1-processed"
        assert dc.tokenizer_dir == "data/exp1-tokenizer"
        assert tc.checkpoint_dir == "exp1-checkpoints"
        assert tc.log_dir == "exp1-logs"

    def test_test_with_target(self):
        """Target overrides test dirs."""
        mc, tc, dc = get_configs(test=True, target="myexp")
        assert mc.d_model == 64  # still test-sized model
        assert dc.raw_dir == "data/myexp-raw"  # target dirs
        assert tc.checkpoint_dir == "myexp-checkpoints"

    @pytest.mark.parametrize("field,value", [
        ("d_model", 512),
        ("n_layers", 12),
        ("dropout", 0.3),
        ("attention_type", "flash"),
        ("pos_emb_type", "rope"),
        ("init_type", "t_fixup"),
    ])
    def test_model_overrides(self, field, value):
        mc, _, _ = get_configs(**{field: value})
        assert getattr(mc, field) == value

    @pytest.mark.parametrize("field,value", [
        ("batch_size", 32),
        ("max_steps", 5000),
        ("learning_rate", 1e-3),
        ("optimizer", "lion"),
        ("mixed_precision", "bf16"),
        ("ema", True),
        ("grad_checkpoint", True),
        ("label_smoothing", 0.1),
        ("grad_accum_steps", 4),
        ("grad_noise", 0.01),
    ])
    def test_training_overrides(self, field, value):
        _, tc, _ = get_configs(**{field: value})
        assert getattr(tc, field) == value

    @pytest.mark.parametrize("field,value", [
        ("dynamic_batching", True),
        ("dataset_caching", True),
        ("tokenizer_type", "unigram"),
        ("vocab_size", 8000),
    ])
    def test_data_overrides(self, field, value):
        _, _, dc = get_configs(**{field: value})
        assert getattr(dc, field) == value

    def test_none_overrides_ignored(self):
        mc, _, _ = get_configs(d_model=None)
        assert mc.d_model == 256  # unchanged

    def test_multiple_overrides(self):
        mc, tc, dc = get_configs(
            d_model=128, n_layers=4, batch_size=16,
            optimizer="lion", dynamic_batching=True,
        )
        assert mc.d_model == 128
        assert mc.n_layers == 4
        assert tc.batch_size == 16
        assert tc.optimizer == "lion"
        assert dc.dynamic_batching is True


class TestAddExperimentArgs:
    def test_adds_all_args(self):
        parser = argparse.ArgumentParser()
        add_experiment_args(parser)
        # Test a selection of args parse correctly
        args = parser.parse_args(["--test", "--d-model", "512", "--optimizer", "lion",
                                  "--ema", "--attention-type", "flash"])
        assert args.test is True
        assert args.d_model == 512
        assert args.optimizer == "lion"
        assert args.ema is True
        assert args.attention_type == "flash"

    def test_defaults_are_none(self):
        parser = argparse.ArgumentParser()
        add_experiment_args(parser)
        args = parser.parse_args([])
        assert args.d_model is None
        assert args.batch_size is None
        assert args.optimizer is None


class TestArgsToOverrides:
    def test_filters_none(self):
        parser = argparse.ArgumentParser()
        add_experiment_args(parser)
        args = parser.parse_args(["--d-model", "128"])
        overrides = args_to_overrides(args)
        assert overrides == {"d_model": 128}
        assert "batch_size" not in overrides

    def test_multiple_overrides(self):
        parser = argparse.ArgumentParser()
        add_experiment_args(parser)
        args = parser.parse_args(["--d-model", "512", "--batch-size", "32", "--ema"])
        overrides = args_to_overrides(args)
        assert overrides["d_model"] == 512
        assert overrides["batch_size"] == 32
        assert overrides["ema"] is True
