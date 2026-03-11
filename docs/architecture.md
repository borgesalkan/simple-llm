# Architecture

## Overview

simple-llm implements a GPT-style decoder-only transformer for next-token prediction. The model is trained on TinyStories and generates coherent short English stories.

## Model Architecture

### Core Design

```
Input tokens → Token Embedding (+Position Embedding) → Dropout
  → [TransformerBlock × N] → RMSNorm → Linear Head → Logits
```

Each `TransformerBlock` uses pre-norm residual connections:

```
x → RMSNorm → CausalSelfAttention → + → RMSNorm → FeedForward → +
│                                    ↑   │                        ↑
└────────────────────────────────────┘   └────────────────────────┘
```

### Default Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| `d_model` | 256 | Embedding dimension |
| `n_layers` | 6 | Transformer blocks |
| `n_head` | 8 | Attention heads (32 dim/head) |
| `block_size` | 256 | Context window |
| `vocab_size` | 3,000 | BPE tokens |
| `dropout` | 0.1 | Applied in attention + FFN |
| `bias` | False | No bias in Linear/attention layers |
| Parameters | ~8-15M | Depends on vocab_size |

### Components

**RMSNorm** (`src/model/transformer.py:RMSNorm`)
Used instead of LayerNorm throughout. Simpler computation (no mean subtraction), comparable performance.

**CausalSelfAttention** (`src/model/transformer.py:CausalSelfAttention`)
Supports three attention variants:
- `standard` — Full multi-head attention with explicit causal mask
- `flash` — Uses `F.scaled_dot_product_attention` with fused kernel (`is_causal=True`)
- `mqa` — Multi-Query Attention: full Q projections, single shared K/V across all heads. 2-3x faster inference, slightly less memory.

**RotaryEmbedding (RoPE)** (`src/model/transformer.py:RotaryEmbedding`)
When `--pos-emb-type rope` is used, replaces learned position embeddings with rotary position encoding. Applies rotation to Q and K in the attention computation. Better length extrapolation than learned embeddings.

**FeedForward** (`src/model/transformer.py:FeedForward`)
Standard 2-layer MLP with GELU activation and 4x expansion ratio: `d_model → 4*d_model → d_model`.

**Weight Tying**
The token embedding and output linear head share the same weight matrix (`lm_head.weight = token_emb.weight`), reducing parameter count.

### Initialization

Two initialization schemes:

**GPT-2 style** (`--init-type gpt2`, default):
- All Linear weights: `N(0, 0.02)`
- Residual projections (`out_proj`, `fc2`): scaled by `1/√(2 × n_layers)`
- All biases: zero (when present)

**T-Fixup** (`--init-type t_fixup`):
- Token/position embeddings scaled by `d^{-1/2}`
- Attention V + output projections scaled by `(9N)^{-1/4}`
- FFN fc2 scaled by `(12N)^{-1/4}`
- Enables training without warmup (set `--warmup-steps 0`)

## Data Pipeline

### Download (`scripts/download_data.py`)

- **Full mode**: Downloads TinyStoriesV2-GPT4 train/valid splits (~2.6GB total)
- **Test mode**: Generates ~100 synthetic template-based stories (no network)

### Tokenization (`scripts/prepare_data.py`)

Three tokenizer types:
- **BPE** (default): Byte-Pair Encoding via HuggingFace `tokenizers`
- **Unigram**: Unigram language model tokenizer
- **Byte**: Raw byte-level (256 bytes + 4 special tokens, no merges)

Steps:
1. Train tokenizer on raw text → saves `tokenizer.json`
2. Encode full corpus → train/valid/test `.npy` arrays (int32 token IDs)
3. Test split: 10% holdout from training data

### Dataset (`src/data/dataset.py`)

- `TokenDataset`: Loads `.npy` memory-mapped, returns `(x, y)` chunks of `block_size` tokens
- `BucketSampler`: Groups sequences by length for `--dynamic-batching`
- `--dataset-caching`: Pre-computes all chunks as tensors in RAM at init
- `--num-workers N`: DataLoader prefetching with `pin_memory=True`

## Training Loop

### Trainer (`src/training/trainer.py`)

The `Trainer` class handles:

1. **Optimizer setup**: AdamW or Lion, with optional CPU offloading
2. **Learning rate schedule**: Linear warmup → cosine decay to 0
3. **Training step**:
   - Forward pass (optional `torch.amp.autocast` for mixed precision)
   - Loss computation (cross-entropy with optional label smoothing)
   - Backward pass (optional `GradScaler` for fp16)
   - Gradient clipping (`max_norm`)
   - Optional gradient noise (annealed variance)
   - Gradient accumulation (step every N mini-batches)
4. **EMA**: Shadow weights updated with exponential moving average (decay=0.999)
5. **Checkpointing**: Saves model, optimizer, scheduler, step, and EMA state. Auto-resumes from latest checkpoint.
6. **Logging**: Step loss, LR, eval metrics. Optional TensorBoard with weight/gradient histograms.
7. **Profiling**: `--profile` runs 5 steps with PyTorch profiler, saves Chrome trace.

### Gradient Checkpointing

When `--grad-checkpoint` is enabled, forward activations are recomputed during backward rather than stored. Saves 50-70% memory at the cost of ~30% slower training.

### Mixed Precision

- `--mixed-precision bf16`: BFloat16 autocast (CUDA only, not MPS)
- `--mixed-precision fp16`: Float16 with dynamic loss scaling via `GradScaler`
- Default: `none` (float32)

### Distributed Training

See [distributed.md](distributed.md) for full details. Key points:
- Uses DDP over Gloo backend (CPU only — MPS not supported by DDP)
- `mp.spawn` for local multi-process (avoids torchrun segfault on macOS)
- SSH-based multi-node orchestration
- Rank-gated logging, checkpointing, and TensorBoard
- DDP wrapping happens after checkpoint resume to avoid `module.` prefix mismatch

## Evaluation

### Single-Pass Metrics (`src/evaluation/metrics.py`)

`evaluate_all()` computes loss, perplexity, and accuracy in one forward pass:
- **Perplexity**: `exp(avg_cross_entropy_loss)` — lower is better
- **Accuracy**: Correct next-token prediction percentage

In distributed mode, each rank processes a shard of batches (`batch_idx % world_size == rank`) and results are aggregated via `dist.all_reduce`.

### Generation (`scripts/evaluate.py`)

Autoregressive sampling with:
- Temperature scaling (0.3, 0.7, 0.9)
- Top-k filtering (k=50)
- Story prompts ("Once upon a time...", etc.)

### Interactive Chat (`scripts/chat.py`)

Loads the best checkpoint and provides a REPL with runtime-adjustable temperature, top-k, and max tokens.

## File Reference

| File | Purpose |
|------|---------|
| `configs/model_config.py` | All config dataclasses, `get_configs()` factory, CLI arg definitions |
| `src/model/transformer.py` | GPT model, attention, RoPE, RMSNorm, initialization |
| `src/training/trainer.py` | Training loop, checkpointing, EMA, profiling, distributed |
| `src/training/distributed.py` | DDP setup, rank utilities, broadcast |
| `src/data/dataset.py` | Dataset, DataLoader, BucketSampler |
| `src/evaluation/metrics.py` | Single-pass perplexity + accuracy with distributed support |
| `src/evaluation/generation.py` | Text generation utilities |
| `src/utils/lion.py` | Lion optimizer implementation |
| `scripts/train.py` | Training script entrypoint |
| `scripts/evaluate.py` | Evaluation and sample generation |
| `scripts/distributed_run.py` | Multi-node SSH orchestrator |
| `scripts/interactive_run.py` | Interactive/mock mode pipeline runner |
