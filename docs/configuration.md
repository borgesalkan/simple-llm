# Configuration Reference

All parameters are configurable via CLI flags to `./run.sh`. The central config lives in `configs/model_config.py` as three dataclasses: `ModelConfig`, `TrainingConfig`, and `DataConfig`.

## Usage Modes

```bash
./run.sh [OPTIONS]          # Standard pipeline
./run.sh --test             # Test mode (synthetic data, tiny model, <30s)
./run.sh --target NAME      # Experiment isolation (NAME-checkpoints/, NAME-logs/, etc.)
./run.sh -i                 # Interactive guided setup
./run.sh --mock             # Dry run (validate config, no execution)
./run.sh -i --mock          # Interactive setup + simulated output
```

## Model Architecture

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--d-model N` | int | 256 | Model embedding dimension |
| `--n-layers N` | int | 6 | Number of transformer layers |
| `--n-head N` | int | 8 | Number of attention heads (must divide d_model) |
| `--block-size N` | int | 256 | Context window / sequence length |
| `--dropout F` | float | 0.1 | Dropout rate (attention + FFN) |
| `--attention-type TYPE` | str | standard | `standard`, `flash`, or `mqa` |
| `--pos-emb-type TYPE` | str | learned | `learned` or `rope` |
| `--init-type TYPE` | str | gpt2 | `gpt2` or `t_fixup` |

## Training

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--batch-size N` | int | 64 | Training batch size |
| `--max-steps N` | int | 10000 | Total optimization steps |
| `--learning-rate F` | float | 3e-4 | Peak learning rate (after warmup) |
| `--weight-decay F` | float | 0.1 | AdamW weight decay |
| `--grad-clip F` | float | 1.0 | Gradient clipping norm |
| `--warmup-steps N` | int | 500 | Linear LR warmup steps |
| `--num-workers N` | int | 0 | DataLoader prefetch workers |
| `--label-smoothing F` | float | 0.0 | Label smoothing for cross-entropy |
| `--optimizer TYPE` | str | adamw | `adamw` or `lion` |
| `--grad-accum-steps N` | int | 1 | Gradient accumulation (effective batch = batch_size x N) |
| `--grad-noise F` | float | 0.0 | Gradient noise stddev (annealed) |

## Experiment Flags

| Flag | Description |
|------|-------------|
| `--ema` | Exponential moving average (decay=0.999) for eval/checkpoints |
| `--grad-checkpoint` | Gradient checkpointing (50-70% less memory, ~30% slower) |
| `--mixed-precision TYPE` | `none`, `fp16`, `bf16` (CUDA only, not MPS) |
| `--cpu-offload` | Offload optimizer states to CPU |
| `--dynamic-batching` | Group sequences by length, pad per-batch |
| `--dataset-caching` | Pre-compute all chunks as tensors in RAM |
| `--tensorboard` | Log loss, LR, weight/gradient histograms to TensorBoard |
| `--profile` | Profile 5 training steps, save Chrome trace, then exit |

## Tokenizer

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--vocab-size N` | int | 3000 | Vocabulary size |
| `--tokenizer-type TYPE` | str | bpe | `bpe`, `unigram`, or `byte` |

## Distributed Training

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--distributed` | flag | — | Enable distributed training |
| `--nodes ADDRS` | str | — | Comma-separated node IPs (implies --distributed) |
| `--nproc N` | int | 1 | Processes per node |
| `--ssh-user USER` | str | — | SSH username for remote nodes |
| `--sync-code` | flag | — | Rsync code to remote nodes before training |
| `--sync-data` | flag | — | Rsync processed data to remote nodes |

## Evaluation Only

| Flag | Description |
|------|-------------|
| `--quantize-int8` | Apply INT8 quantization at evaluation time |

## Special Modes

### Test Mode (`--test`)

Overrides all configs to tiny values for fast validation:

| Parameter | Full | Test |
|-----------|------|------|
| d_model | 256 | 64 |
| n_layers | 6 | 2 |
| n_head | 8 | 4 |
| block_size | 256 | 64 |
| batch_size | 64 | 8 |
| max_steps | 10000 | 20 |
| warmup_steps | 500 | 5 |
| Data | TinyStories (~2.6GB) | Synthetic (~100 stories) |
| Directories | `data/raw/`, `checkpoints/` | `data/test-raw/`, `checkpoints-test/` |
| Time | ~3-5 hours | <30 seconds |

### Target Mode (`--target NAME`)

Isolates all artifacts into prefixed directories:

```
data/NAME-raw/
data/NAME-processed/
data/NAME-tokenizer/
NAME-checkpoints/
NAME-logs/
```

Combine with `--test` for fast isolated experiments: `./run.sh --test --target quick-check`

### Interactive Mode (`-i`)

Launches a guided setup that asks about each configuration category:

1. Test mode? (Y/n)
2. Experiment target name
3. Distributed training? → node addresses, SSH credentials per node
4. Model architecture (d_model, n_layers, n_head, etc.)
5. Training parameters (batch_size, learning_rate, etc.)
6. Experiment features (EMA, gradient checkpointing, mixed precision, etc.)
7. Tokenizer settings
8. Data loading options

Pre-set CLI flags are shown as defaults. Press Enter to accept the default, or type a new value.

### Mock Mode (`--mock`)

Validates the configuration and shows a simulated pipeline run without executing anything. Useful for:
- Verifying CLI flags are parsed correctly
- Previewing what the pipeline will do
- Testing interactive mode without waiting for training

## Config Internals

The config system uses three dataclasses in `configs/model_config.py`:

```python
ModelConfig   # vocab_size, d_model, n_layers, n_head, block_size, dropout, ...
TrainingConfig  # batch_size, max_steps, learning_rate, optimizer, ema, ...
DataConfig    # raw_dir, processed_dir, tokenizer_dir, vocab_size, tokenizer_type, ...
```

The `get_configs(test=False, target=None, **overrides)` factory returns all three. CLI args are converted to overrides via `args_to_overrides(args)`.

## Examples

```bash
# Baseline full training
./run.sh

# Quick validation
./run.sh --test

# Best practices combo
./run.sh --target best --attention-type flash --label-smoothing 0.1 \
    --ema --grad-accum-steps 4 --num-workers 2

# Memory-efficient training
./run.sh --target memory --grad-checkpoint --mixed-precision bf16 --cpu-offload

# Architecture exploration
./run.sh --target rope-mqa --pos-emb-type rope --attention-type mqa
./run.sh --target tfixup --init-type t_fixup --warmup-steps 0

# Profile and exit
./run.sh --profile

# Distributed (2 local workers)
./run.sh --distributed --nproc 2 --target dist-test

# Interactive dry run
./run.sh -i --mock
```
