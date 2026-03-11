# simple-llm

A small English LLM built and trained locally on a MacBook (64GB RAM, Apple Silicon). End-to-end: data download, tokenization, training, evaluation, and interactive chat — all in one pipeline.

## Quick Start

```bash
# Setup
cd simple-llm
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Quick validation (<30 seconds)
./run.sh --test

# Full training (~3-5 hours)
./run.sh

# Chat with your model
./chat.sh
```

## What This Project Does

Trains a GPT-style decoder-only transformer on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) — a dataset of simple English stories designed for small language models. The model learns to generate coherent short stories from prompts like "Once upon a time..."

**Key specs:**
- ~8-15M parameters (configurable)
- 256-dim, 6-layer, 8-head transformer
- BPE tokenizer with 3,000 token vocabulary
- Trains on MPS (Apple GPU) or CPU
- 44 configurable experiment techniques

## Pipeline

```
./run.sh
  ├── Step 1: Check setup (dependencies)
  ├── Step 2a: Download data (TinyStories, ~2.6GB)
  ├── Step 2b: Tokenize & encode (BPE → numpy arrays)
  ├── Step 3-4: Train model (10,000 steps, cosine LR decay)
  └── Step 5: Evaluate & generate sample stories
```

Each step is skippable — if data is already downloaded or the model is already trained, the pipeline picks up where it left off.

## Running Experiments

Every parameter is configurable via CLI flags:

```bash
# Custom experiment with isolated artifacts
./run.sh --target my-exp --dropout 0.2 --learning-rate 1e-3

# Flash Attention + RoPE
./run.sh --target flash-rope --attention-type flash --pos-emb-type rope

# Mixed precision + gradient accumulation
./run.sh --target amp --mixed-precision bf16 --grad-accum-steps 4

# Lion optimizer
./run.sh --target lion-test --optimizer lion

# Interactive guided setup
./run.sh -i

# Dry run (validate config, no execution)
./run.sh --mock --target my-exp --dropout 0.2

# See all options
./run.sh --help
```

The `--target NAME` flag isolates all artifacts (data, checkpoints, logs) into `NAME-*` directories so experiments don't interfere with each other.

## Interactive Chat

```bash
./chat.sh
# or with options:
./chat.sh --temperature 0.5 --top-k 30 --max-tokens 150
```

```
You> Once upon a time there was a
Model> Once upon a time there was a little girl named Lily...

You> /temp 0.3
  Temperature set to 0.3

You> /quit
Bye!
```

Commands: `/temp N`, `/topk N`, `/tokens N`, `/quit`

## Distributed Training

Train across multiple processes or nodes:

```bash
# Local: 2 workers via mp.spawn
./run.sh --distributed --nproc 2 --target dist-test

# Multi-node via SSH
./run.sh --distributed --nodes 192.168.1.10,192.168.1.11 --nproc 2 --sync-data

# Interactive distributed setup (prompts for SSH credentials per node)
./run.sh -i --distributed
```

See [docs/distributed.md](docs/distributed.md) for details.

## Test Mode

Validates the entire pipeline end-to-end in under 30 seconds using synthetic data and a tiny model:

```bash
./run.sh --test
```

Test mode uses: `d_model=64, n_layers=2, n_head=4, block_size=64, batch_size=8, max_steps=20` with separate directories (`data/test-*`, `checkpoints-test/`).

## Project Structure

```
simple-llm/
├── configs/
│   └── model_config.py      # ModelConfig, TrainingConfig, DataConfig dataclasses
├── src/
│   ├── model/
│   │   └── transformer.py    # GPT model, attention variants, RoPE, RMSNorm
│   ├── training/
│   │   ├── trainer.py        # Training loop, checkpointing, EMA, profiling
│   │   └── distributed.py    # DDP utilities (Gloo backend)
│   ├── data/
│   │   └── dataset.py        # Dataset, DataLoader, BucketSampler
│   ├── evaluation/
│   │   ├── metrics.py        # Perplexity, accuracy (single-pass, distributed)
│   │   └── generation.py     # Text generation utilities
│   └── utils/
│       └── lion.py           # Lion optimizer implementation
├── scripts/
│   ├── download_data.py      # Download TinyStories or generate synthetic data
│   ├── prepare_data.py       # Train tokenizer, encode to numpy
│   ├── train.py              # Training entrypoint
│   ├── evaluate.py           # Evaluation & sample generation
│   ├── chat.py               # Interactive chat session
│   ├── check_setup.py        # Verify dependencies
│   ├── distributed_run.py    # Multi-node orchestrator (SSH, mp.spawn)
│   └── interactive_run.py    # Interactive/mock mode runner
├── docs/
│   ├── architecture.md       # Model architecture details
│   ├── configuration.md      # All CLI flags and config options
│   ├── distributed.md        # Distributed training guide
│   └── experiments.md        # 44 experiment techniques tracker
├── tests/                    # Test suite (168 tests)
├── run.sh                    # Main pipeline script
├── run_tests.sh              # Test runner with stats and coverage
├── chat.sh                   # Chat launcher
└── requirements.txt          # Python dependencies
```

## Testing

Run the full test suite (168 tests across model, data, training, config, and interactive runner):

```bash
./run_tests.sh                    # All tests with stats
./run_tests.sh --unit             # Unit tests only
./run_tests.sh --interactive      # Interactive runner tests only
./run_tests.sh -k "attention"     # Filter by name
./run_tests.sh --coverage         # With coverage report
```

See [docs/testing.md](docs/testing.md) for full details.

## Documentation

- **[Architecture](docs/architecture.md)** — Model design, attention variants, training loop internals
- **[Configuration](docs/configuration.md)** — Complete reference for all CLI flags and config options
- **[Distributed Training](docs/distributed.md)** — Multi-process and multi-node setup
- **[Experiments](docs/experiments.md)** — 44 implemented techniques with status and CLI flags
- **[Testing](docs/testing.md)** — Test suite overview, run_tests.sh options, and what each test validates

## Requirements

- Python 3.10+
- macOS with Apple Silicon (MPS) recommended, CPU also supported
- 64GB RAM recommended for full training, 8GB sufficient for test mode
- ~3GB disk for TinyStories dataset

### Dependencies

```
torch>=2.1.0
tokenizers>=0.15.0
datasets>=2.16.0
requests>=2.31.0
tqdm>=4.66.0
numpy<2
matplotlib>=3.8.0
```

Optional: `paramiko` (for interactive distributed mode with password-based SSH), `tensorboard` (for training visualization).
