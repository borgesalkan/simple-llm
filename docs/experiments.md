# Experiment Tracker

All experiments are configurable via `./run.sh` flags. Use `--target NAME` to isolate each experiment's artifacts.

**Status key:** DONE = implemented and working

## Quick Start

```bash
# See all available params
./run.sh --help

# Quick validation of full pipeline
./run.sh --test

# Run an experiment with custom dropout
./run.sh --target dropout02 --dropout 0.2

# Compare vocabulary sizes
./run.sh --target vocab1k --vocab-size 1000
./run.sh --target vocab8k --vocab-size 8000

# Try Lion optimizer
./run.sh --target lion-exp --optimizer lion

# Mixed precision training
./run.sh --target amp-bf16 --mixed-precision bf16

# Flash Attention + RoPE
./run.sh --target flash-rope --attention-type flash --pos-emb-type rope
```

---

## 1. Data Pipeline

| # | Technique | Status | CLI Flag | Notes |
|---|-----------|--------|----------|-------|
| 1 | Dynamic batching | DONE | `--dynamic-batching` | Groups stories by length, pads per-batch. Uses BucketSampler |
| 2 | Prefetching | DONE | `--num-workers N` | Set to 2-4 for async data loading. pin_memory=True by default |
| 3 | Dataset caching | DONE | `--dataset-caching` | Pre-computes all chunks as tensors in RAM at init |

## 2. Model Architecture

| # | Technique | Status | CLI Flag | Notes |
|---|-----------|--------|----------|-------|
| 1 | Weight tying | DONE | — | Embedding & output weights shared (`transformer.py:115`) |
| 2 | Pre-LN (LayerNorm placement) | DONE | — | LayerNorm before attention (pre-norm residual) |
| 3 | RMSNorm | DONE | — | Used instead of LayerNorm throughout |

## 3. Precision & Numerics

| # | Technique | Status | CLI Flag | Notes |
|---|-----------|--------|----------|-------|
| 1 | Mixed precision (BF16/FP16) | DONE | `--mixed-precision bf16/fp16` | Uses torch.amp.autocast (CUDA). MPS: not yet supported by PyTorch |
| 2 | Dynamic loss scaling | DONE | — | GradScaler enabled automatically with fp16 on CUDA |
| 3 | INT8 quantization (inference) | DONE | `--quantize-int8` | torch.ao.quantization.quantize_dynamic on Linear layers |

## 4. Optimizer & Training Algorithm

| # | Technique | Status | CLI Flag | Notes |
|---|-----------|--------|----------|-------|
| 1 | Lion optimizer | DONE | `--optimizer lion` | EvoLved Sign Momentum. 2x less memory than AdamW |
| 2 | Cosine decay with warmup | DONE | `--warmup-steps`, `--max-steps` | Implemented in trainer._get_lr() |
| 3 | EMA (Exponential Moving Average) | DONE | `--ema` | Shadow weights used for eval/checkpoints. decay=0.999 |

## 5. Memory Optimizations

| # | Technique | Status | CLI Flag | Notes |
|---|-----------|--------|----------|-------|
| 1 | Gradient accumulation | DONE | `--grad-accum-steps N` | Effective batch = batch_size × N |
| 2 | Gradient checkpointing | DONE | `--grad-checkpoint` | Recomputes activations during backward. 50-70% less memory |
| 3 | CPU offloading | DONE | `--cpu-offload` | Optimizer states on CPU. Trades speed for GPU memory |

## 6. Gradient & Optimization Flow

| # | Technique | Status | CLI Flag | Notes |
|---|-----------|--------|----------|-------|
| 1 | Gradient clipping | DONE | `--grad-clip F` | Default 1.0. Essential for transformers |
| 2 | Learning rate warmup | DONE | `--warmup-steps N` | Default 500. Linear warmup |
| 3 | Gradient noise | DONE | `--grad-noise F` | Neelakantan et al. Annealed variance: σ/(1+t)^0.55 |

## 7. Regularization

| # | Technique | Status | CLI Flag | Notes |
|---|-----------|--------|----------|-------|
| 1 | Dropout tuning | DONE | `--dropout F` | Try 0.0, 0.1, 0.2. Default: 0.1 |
| 2 | Weight decay tuning | DONE | `--weight-decay F` | Try 0.01, 0.1, 0.2. Default: 0.1 |
| 3 | Label smoothing | DONE | `--label-smoothing F` | Passed to F.cross_entropy. Try 0.1 |

## 8. Initialization

| # | Technique | Status | CLI Flag | Notes |
|---|-----------|--------|----------|-------|
| 1 | GPT-2 style init | DONE | `--init-type gpt2` | Default. N(0, 0.02) with residual scaling |
| 2 | Residual scaling | DONE | — | Residual projections scaled by 1/√(2·n_layers) |
| 3 | T-Fixup | DONE | `--init-type t_fixup` | Enables training without warmup. Set --warmup-steps 0 |

## 9. Attention-Specific

| # | Technique | Status | CLI Flag | Notes |
|---|-----------|--------|----------|-------|
| 1 | Multi-Query Attention (MQA) | DONE | `--attention-type mqa` | Shared K/V across heads. 2-3x faster inference |
| 2 | Flash Attention | DONE | `--attention-type flash` | Uses F.scaled_dot_product_attention. Fused kernel |
| 3 | RoPE embeddings | DONE | `--pos-emb-type rope` | Rotary position embeddings. Better length extrapolation |

## 10. Tokenizer

| # | Technique | Status | CLI Flag | Notes |
|---|-----------|--------|----------|-------|
| 1 | Vocabulary size tuning | DONE | `--vocab-size N` | Try 1000, 3000, 8000 |
| 2 | BPE vs Unigram | DONE | `--tokenizer-type unigram` | Unigram tokenizer via HuggingFace tokenizers |
| 3 | Byte-level tokenization | DONE | `--tokenizer-type byte` | 260 vocab (256 bytes + 4 special). No merges |

## 11. Profiling & Debugging

| # | Technique | Status | CLI Flag | Notes |
|---|-----------|--------|----------|-------|
| 1 | TensorBoard logging | DONE | `--tensorboard` | Logs loss, perplexity, LR, weight/gradient histograms |
| 2 | Gradient histogram logging | DONE | `--tensorboard` | Logged at each eval_interval via TensorBoard |
| 3 | PyTorch Profiler | DONE | `--profile` | Profiles 5 steps, saves Chrome trace to logs/ |

## 12. Distributed Training

| # | Technique | Status | CLI Flag | Notes |
|---|-----------|--------|----------|-------|
| 1 | DDP over Gloo (CPU) | DONE | `--distributed --nproc N` | mp.spawn for local, SSH for multi-node |
| 2 | Single-pass evaluation | DONE | — | Merged perplexity + accuracy into one forward pass (2x faster) |
| 3 | Multi-node orchestration | DONE | `--nodes ADDRS` | SSH-based with rsync for code/data sync |
| 4 | Interactive mode | DONE | `-i` | Prompts for confirmation of settings before running |

## 13. Model Scaling (Configurable)

| Parameter | CLI Flag | Default | Notes |
|-----------|----------|---------|-------|
| Model dimension | `--d-model N` | 256 | Width of transformer |
| Layers | `--n-layers N` | 6 | Depth of transformer |
| Attention heads | `--n-head N` | 8 | Must divide d_model evenly |
| Context window | `--block-size N` | 256 | Sequence length |
| Batch size | `--batch-size N` | 64 | Training batch size |
| Training steps | `--max-steps N` | 10000 | Total optimization steps |
| Learning rate | `--learning-rate F` | 3e-4 | Peak LR after warmup |

---

## Summary

| Category | Total | Status |
|----------|-------|--------|
| Data Pipeline | 3 | ALL DONE |
| Model Architecture | 3 | ALL DONE |
| Precision & Numerics | 3 | ALL DONE |
| Optimizer & Training | 3 | ALL DONE |
| Memory Optimizations | 3 | ALL DONE |
| Gradient & Optimization | 3 | ALL DONE |
| Regularization | 3 | ALL DONE |
| Initialization | 3 | ALL DONE |
| Attention-Specific | 3 | ALL DONE |
| Tokenizer | 3 | ALL DONE |
| Profiling & Debugging | 3 | ALL DONE |
| Distributed Training | 4 | ALL DONE |
| Model Scaling | 7 | ALL CONFIGURABLE |
| **Total** | **44** | **ALL DONE** |

---

## Suggested Experiment Combos

```bash
# Baseline (current best)
./run.sh --target baseline

# Kitchen sink: best practices combo
./run.sh --target best --attention-type flash --label-smoothing 0.1 \
    --ema --grad-accum-steps 4 --num-workers 2

# Memory-efficient training
./run.sh --target memory --grad-checkpoint --mixed-precision bf16 --cpu-offload

# Fast experiment iteration
./run.sh --target fast-iter --attention-type flash --mixed-precision bf16 \
    --num-workers 2 --dataset-caching

# Architecture exploration
./run.sh --target rope-mqa --pos-emb-type rope --attention-type mqa
./run.sh --target tfixup --init-type t_fixup --warmup-steps 0

# Distributed training (2 local workers)
./run.sh --distributed --nproc 2 --target dist-test

# Multi-node distributed
./run.sh --distributed --nodes 192.168.1.10,192.168.1.11 --nproc 2 --sync-data

# Interactive distributed setup
./run.sh --distributed -i --target my-exp
```
