# Testing

simple-llm includes a comprehensive test suite covering the model, data pipeline, training components, configuration, and interactive runner.

## Quick Start

```bash
# Run all tests
./run_tests.sh

# Verbose output
./run_tests.sh -v

# With coverage report
./run_tests.sh --coverage
```

## Test Suite Overview

| File | Tests | What It Covers |
|---|---|---|
| `tests/test_configs.py` | 34 | Config defaults, `get_configs()` with test/target/overrides, argparse integration, `args_to_overrides` |
| `tests/test_model.py` | 44 | RMSNorm, RoPE, attention variants (standard/flash/MQA), GPT forward/generate, all config combinations, label smoothing, gradient checkpointing |
| `tests/test_dataset.py` | 23 | TokenDataset, CachedTokenDataset, DynamicBatchDataset, BucketSampler, dynamic collate, dataloader factory |
| `tests/test_optimizers.py` | 13 | Lion optimizer (various betas, weight decay, multiple steps), CPUOffloadOptimizer (step, zero_grad, state_dict) |
| `tests/test_ema.py` | 9 | EMA init, update, apply/restore cycle, state_dict roundtrip, various decay rates |
| `tests/test_evaluation.py` | 10 | `evaluate_all`, `evaluate_perplexity`, `evaluate_accuracy` with various batch sizes and max_batches |
| `tests/test_interactive.py` | 35 | Helper functions (`ask_yn`, `ask_str`, `ask_int`, `ask_choice`), override parsing, mock mode setup, `_show_mock_pipeline`, interactive mode with mocked user input |

**Total: 168 tests**

## run_tests.sh Options

```
Usage: ./run_tests.sh [OPTIONS] [PYTEST_ARGS...]

Options:
  -h, --help          Show this help message
  -v, --verbose       Verbose output (pytest -v)
  -q, --quiet         Quiet output (pytest -q)
  -s, --stats         Show detailed test stats (durations, slowest tests)
  --coverage          Run with coverage report
  --unit              Run unit tests only (exclude interactive tests)
  --interactive       Run interactive tests only
  --file FILE         Run tests from a specific file
  --quick             Run fast tests only (skip slow ones)
  -k EXPR             Run tests matching expression (passed to pytest -k)
```

## Examples

```bash
# Run all tests with stats (default)
./run_tests.sh

# Unit tests only (skip interactive runner tests)
./run_tests.sh --unit

# Interactive runner tests only
./run_tests.sh --interactive

# Single test file
./run_tests.sh --file tests/test_model.py

# Filter by test name
./run_tests.sh -k "attention"
./run_tests.sh -k "GPT"
./run_tests.sh -k "mock"

# Coverage report
./run_tests.sh --coverage

# Pass extra pytest args
./run_tests.sh -v --tb=long
```

## What the Tests Validate

### Model (`test_model.py`)

- **Components**: RMSNorm output shape and normalization, RotaryEmbedding cache building and extension, `_rotate_half` correctness, `_apply_rotary` shape preservation
- **Attention**: Standard attention with causal mask, Flash Attention via `scaled_dot_product_attention`, Multi-Query Attention (shared K/V), all combinations with RoPE
- **GPT model**: Forward pass (logits only and with targets), loss mask for dynamic batching, autoregressive generation with top-k sampling, weight tying between embedding and LM head, label smoothing effect on loss, gradient checkpointing backward pass, sequence length validation
- **Parameterized configs**: All attention types × position embedding types × init types tested in combination

### Configuration (`test_configs.py`)

- Default values for `ModelConfig`, `TrainingConfig`, `DataConfig`
- `get_configs()` factory with `test=True`, `target="exp1"`, and combined modes
- Individual field overrides (parameterized across all config fields)
- `None` overrides are correctly ignored
- `add_experiment_args()` adds all CLI flags to argparse
- `args_to_overrides()` filters `None` values and converts correctly

### Data Pipeline (`test_dataset.py`)

- `TokenDataset`: correct length calculation, chunk shapes, x/y offset by 1, various block sizes
- `CachedTokenDataset`: same output as `TokenDataset`, pre-computed tensors
- `DynamicBatchDataset`: story splitting at EOS tokens, sorted by length, capped at block_size
- `BucketSampler`: all indices covered, batch shuffling
- `_dynamic_collate`: correct padding and mask generation
- `create_dataloader()`: basic, cached, and dynamic batching modes

### Training Components (`test_optimizers.py`, `test_ema.py`)

- **Lion optimizer**: parameter updates, weight decay, zero_grad, multiple steps, various beta configurations
- **CPUOffloadOptimizer**: step syncs params to/from CPU, zero_grad (set_to_none and zero modes), param_groups, state_dict
- **EMA**: shadow copies params on init, update moves shadow toward params, apply_shadow/restore cycle preserves original params, state_dict roundtrip, various decay rates

### Evaluation (`test_evaluation.py`)

- `evaluate_all` returns (loss, perplexity, accuracy) with correct types and ranges
- Loss is positive, perplexity >= 1.0, accuracy in [0, 1]
- `max_batches` parameter limits evaluation
- Various batch sizes work correctly
- Legacy wrappers (`evaluate_perplexity`, `evaluate_accuracy`) delegate correctly

### Interactive Runner (`test_interactive.py`)

- **Helper functions**: `ask_yn` with all input variants and defaults, `ask_str` with defaults and whitespace, `ask_int` type conversion, `ask_choice` with valid/invalid/empty input
- **Override parsing**: `_parse_override_values` handles flags with values, boolean flags, and non-flag args; `_remove_flag` removes flags with and without values
- **Mock mode**: `interactive_setup` with `--mock` for test mode, target mode, overrides, distributed, and distributed with nodes
- **Pipeline args**: `build_pipeline_args` constructs correct CLI args from config dict
- **Mock pipeline output**: `_show_mock_pipeline` produces expected output for default, test, target, distributed, and override configurations
- **Interactive mode**: Full interactive flow with mocked `input()` — all defaults, test mode selection, target entry, and cancellation
