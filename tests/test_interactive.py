"""Tests for scripts/interactive_run.py — helpers, mock mode, and interactive setup."""

import pytest
from unittest.mock import patch, MagicMock

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.interactive_run import (
    ask_yn, ask_str, ask_int, ask_choice,
    _parse_override_values, _remove_flag,
    interactive_setup, build_pipeline_args,
    _show_mock_pipeline,
)


# --- Helper function tests ---

class TestAskYn:
    @pytest.mark.parametrize("user_input,default,expected", [
        ("y", True, True),
        ("Y", True, True),
        ("yes", True, True),
        ("n", True, False),
        ("N", True, False),
        ("no", True, False),
        ("", True, True),     # default=True
        ("", False, False),   # default=False
        ("y", False, True),
        ("n", False, False),
    ])
    def test_ask_yn(self, user_input, default, expected):
        with patch("builtins.input", return_value=user_input):
            assert ask_yn("test?", default=default) == expected


class TestAskStr:
    @pytest.mark.parametrize("user_input,default,expected", [
        ("hello", "", "hello"),
        ("", "default_val", "default_val"),
        ("custom", "default_val", "custom"),
        ("  spaces  ", "", "spaces"),
    ])
    def test_ask_str(self, user_input, default, expected):
        with patch("builtins.input", return_value=user_input):
            assert ask_str("prompt", default=default) == expected


class TestAskInt:
    @pytest.mark.parametrize("user_input,default,expected", [
        ("42", 10, 42),
        ("", 10, 10),
        ("0", 5, 0),
        ("999", 1, 999),
    ])
    def test_ask_int(self, user_input, default, expected):
        with patch("builtins.input", return_value=user_input):
            assert ask_int("prompt", default=default) == expected


class TestAskChoice:
    @pytest.mark.parametrize("user_input,default,expected", [
        ("adamw", "adamw", "adamw"),
        ("lion", "adamw", "lion"),
        ("", "adamw", "adamw"),
        ("invalid", "adamw", "adamw"),  # falls back to default
    ])
    def test_ask_choice(self, user_input, default, expected):
        with patch("builtins.input", return_value=user_input):
            result = ask_choice("prompt", ["adamw", "lion"], default=default)
            assert result == expected


# --- Override parsing tests ---

class TestParseOverrideValues:
    def test_empty(self):
        assert _parse_override_values([]) == {}

    def test_flag_with_value(self):
        result = _parse_override_values(["--d-model", "512"])
        assert result == {"d_model": "512"}

    def test_boolean_flag(self):
        result = _parse_override_values(["--ema"])
        assert result == {"ema": True}

    def test_multiple(self):
        result = _parse_override_values([
            "--d-model", "512", "--ema", "--optimizer", "lion",
        ])
        assert result == {"d_model": "512", "ema": True, "optimizer": "lion"}

    def test_non_flag_args_skipped(self):
        result = _parse_override_values(["random", "--flag", "val"])
        assert result == {"flag": "val"}


class TestRemoveFlag:
    def test_removes_flag_with_value(self):
        overrides = ["--d-model", "512", "--ema"]
        _remove_flag(overrides, "--d-model")
        assert overrides == ["--ema"]

    def test_removes_boolean_flag(self):
        overrides = ["--ema", "--d-model", "256"]
        _remove_flag(overrides, "--ema")
        assert overrides == ["--d-model", "256"]

    def test_noop_if_not_present(self):
        overrides = ["--d-model", "512"]
        _remove_flag(overrides, "--ema")
        assert overrides == ["--d-model", "512"]


# --- Mock mode tests ---

class TestInteractiveSetupMock:
    """Test interactive_setup with mock flag (non-interactive, dry run)."""

    def test_mock_test_mode(self):
        config = interactive_setup(
            ["--test", "--mock"],
            is_interactive=False,
        )
        assert config["test"] is True
        assert config["mock"] is True
        assert config["distributed"] is False

    def test_mock_target_mode(self):
        config = interactive_setup(
            ["--mock", "--target", "exp1"],
            is_interactive=False,
        )
        assert config["target"] == "exp1"
        assert config["mock"] is True

    def test_mock_with_overrides(self):
        config = interactive_setup(
            ["--mock", "--test", "--d-model", "128", "--optimizer", "lion"],
            is_interactive=False,
        )
        assert config["test"] is True
        assert "--d-model" in config["pipeline_overrides"]
        assert "128" in config["pipeline_overrides"]
        assert "--optimizer" in config["pipeline_overrides"]
        assert "lion" in config["pipeline_overrides"]

    def test_mock_distributed(self):
        config = interactive_setup(
            ["--mock", "--distributed", "--nproc", "2"],
            is_interactive=False,
        )
        assert config["distributed"] is True
        assert config["nproc"] == 2

    def test_mock_distributed_with_nodes(self):
        config = interactive_setup(
            ["--mock", "--distributed", "--nodes", "10.0.0.1,10.0.0.2"],
            is_interactive=False,
        )
        assert config["distributed"] is True
        assert len(config["node_credentials"]) == 2
        assert config["sync_code"] is True


class TestBuildPipelineArgs:
    def test_test_mode(self):
        config = {"test": True, "target": "", "pipeline_overrides": []}
        args = build_pipeline_args(config)
        assert args == ["--test"]

    def test_target(self):
        config = {"test": False, "target": "exp1", "pipeline_overrides": []}
        args = build_pipeline_args(config)
        assert args == ["--target", "exp1"]

    def test_with_overrides(self):
        config = {
            "test": True, "target": "",
            "pipeline_overrides": ["--d-model", "128"],
        }
        args = build_pipeline_args(config)
        assert "--test" in args
        assert "--d-model" in args
        assert "128" in args


class TestShowMockPipeline:
    """Test that _show_mock_pipeline runs without error for various configs."""

    def test_mock_default(self, capsys):
        config = {
            "test": False, "target": "", "distributed": False,
            "nproc": 1, "node_credentials": [],
            "pipeline_overrides": [], "mock": True,
        }
        _show_mock_pipeline(config)
        captured = capsys.readouterr()
        assert "Simulated Pipeline Execution" in captured.out
        assert "[MOCK]" in captured.out

    def test_mock_test(self, capsys):
        config = {
            "test": True, "target": "", "distributed": False,
            "nproc": 1, "node_credentials": [],
            "pipeline_overrides": [], "mock": True,
        }
        _show_mock_pipeline(config)
        captured = capsys.readouterr()
        assert "Simulated Pipeline Execution" in captured.out
        assert "<30 seconds" in captured.out

    def test_mock_target(self, capsys):
        config = {
            "test": False, "target": "myexp", "distributed": False,
            "nproc": 1, "node_credentials": [],
            "pipeline_overrides": [], "mock": True,
        }
        _show_mock_pipeline(config)
        captured = capsys.readouterr()
        assert "myexp" in captured.out

    def test_mock_distributed(self, capsys):
        config = {
            "test": False, "target": "", "distributed": True,
            "nproc": 2, "node_credentials": [],
            "pipeline_overrides": [], "mock": True,
        }
        _show_mock_pipeline(config)
        captured = capsys.readouterr()
        assert "distributed" in captured.out.lower()

    def test_mock_with_overrides(self, capsys):
        config = {
            "test": True, "target": "", "distributed": False,
            "nproc": 1, "node_credentials": [],
            "pipeline_overrides": ["--d-model", "512", "--ema"], "mock": True,
        }
        _show_mock_pipeline(config)
        captured = capsys.readouterr()
        assert "Active overrides" in captured.out
        assert "--d-model" in captured.out


# --- Interactive mode tests (mocked input) ---

class TestInteractiveSetupInteractive:
    """Test interactive_setup with is_interactive=True and mocked user input."""

    def _mock_inputs(self, responses):
        """Create a side_effect generator for input() calls."""
        return iter(responses)

    def test_interactive_all_defaults(self):
        """User presses Enter through everything (all defaults)."""
        responses = [
            "",      # test mode? -> default (no, since known.test=False)
            "",      # target? -> default (skip)
            "",      # distributed? -> default (no)
            "",      # customize model? -> default (no)
            "",      # customize training? -> default (no)
            "",      # customize experiments? -> default (no)
            "",      # customize tokenizer? -> default (no)
            "",      # customize data loading? -> default (no)
            "y",     # proceed? -> yes
        ]
        with patch("builtins.input", side_effect=responses):
            config = interactive_setup([], is_interactive=True)
        assert config["test"] is False
        assert config["target"] == ""
        assert config["distributed"] is False

    def test_interactive_test_mode(self):
        """User selects test mode."""
        responses = [
            "y",     # test mode? -> yes
            "",      # target? -> skip
            "",      # distributed? -> no
            "",      # customize model? -> no
            "",      # customize training? -> no
            "",      # customize experiments? -> no
            "",      # customize tokenizer? -> no
            "",      # customize data loading? -> no
            "y",     # proceed?
        ]
        with patch("builtins.input", side_effect=responses):
            config = interactive_setup([], is_interactive=True)
        assert config["test"] is True

    def test_interactive_with_target(self):
        """User enters a target name."""
        responses = [
            "n",         # test mode? -> no
            "myexp",     # target? -> myexp
            "n",         # distributed? -> no
            "n",         # customize model? -> no
            "n",         # customize training? -> no
            "n",         # customize experiments? -> no
            "n",         # customize tokenizer? -> no
            "n",         # customize data loading? -> no
            "y",         # proceed?
        ]
        with patch("builtins.input", side_effect=responses):
            config = interactive_setup([], is_interactive=True)
        assert config["target"] == "myexp"

    def test_interactive_cancel(self):
        """User cancels at confirmation."""
        responses = [
            "",      # test mode
            "",      # target
            "",      # distributed
            "",      # model
            "",      # training
            "",      # experiments
            "",      # tokenizer
            "",      # data loading
            "n",     # proceed? -> NO
        ]
        with patch("builtins.input", side_effect=responses):
            with pytest.raises(SystemExit):
                interactive_setup([], is_interactive=True)
