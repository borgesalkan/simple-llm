#!/bin/bash
set -e

cd "$(dirname "$0")"
source .venv/bin/activate

# --- Help ---
show_help() {
    cat << 'HELPEOF'
Usage: ./run.sh [OPTIONS]

Run the full training pipeline: download -> tokenize -> train -> evaluate.

Core Options:
  --test                 Test mode: tiny model, synthetic data (<30s)
  --target NAME          Experiment folder prefix (e.g., exp1 -> exp1-raw/, exp1-checkpoints/)
  -i                     Interactive mode: guided setup for all options
  --mock                 Dry run: validate config and show simulated pipeline (no execution)
  -h, --help             Show this help message

Model Architecture:
  --d-model N            Model dimension (default: 256)
  --n-layers N           Transformer layers (default: 6)
  --n-head N             Attention heads (default: 8)
  --block-size N         Context window size (default: 256)
  --dropout F            Dropout rate (default: 0.1)
  --attention-type TYPE  standard, flash, mqa (default: standard)
  --pos-emb-type TYPE    learned, rope (default: learned)
  --init-type TYPE       gpt2, t_fixup (default: gpt2)

Training:
  --batch-size N         Batch size (default: 64)
  --max-steps N          Training steps (default: 10000)
  --learning-rate F      Peak learning rate (default: 3e-4)
  --weight-decay F       Weight decay (default: 0.1)
  --grad-clip F          Gradient clipping norm (default: 1.0)
  --warmup-steps N       LR warmup steps (default: 500)
  --num-workers N        DataLoader workers for prefetching (default: 0)
  --label-smoothing F    Label smoothing factor (default: 0.0)
  --optimizer TYPE       Optimizer: adamw, lion (default: adamw)
  --grad-accum-steps N   Gradient accumulation steps (default: 1)
  --grad-noise F         Gradient noise stddev (default: 0.0)

Experiments:
  --ema                  Exponential moving average for evaluation
  --grad-checkpoint      Gradient checkpointing (save memory, slower)
  --mixed-precision TYPE none, fp16, bf16 (default: none)
  --cpu-offload          Offload optimizer states to CPU
  --dynamic-batching     Dynamic batching by sequence length
  --dataset-caching      Cache dataset tensors in RAM
  --tensorboard          TensorBoard logging (loss, LR, gradient histograms)
  --profile              Profile training for 5 steps and exit

Distributed:
  --distributed          Enable distributed training/evaluation
  --nodes ADDRS          Comma-separated node addresses (e.g., "192.168.1.10,192.168.1.11")
  --nproc N              Processes per node (default: 1)
  --ssh-user USER        SSH username for remote nodes
  --sync-code            Rsync code to remote nodes before running
  --sync-data            Rsync processed data to remote nodes

Tokenizer:
  --vocab-size N         Vocabulary size (default: 3000)
  --tokenizer-type TYPE  bpe, unigram, byte (default: bpe)

Evaluation Only:
  --quantize-int8        Apply INT8 quantization at evaluation (pass to evaluate.py)

Examples:
  ./run.sh --test                                    # Quick validation (<30s)
  ./run.sh --target exp1 --dropout 0.2               # Experiment with higher dropout
  ./run.sh --target big-vocab --vocab-size 8000       # Test larger vocabulary
  ./run.sh --target fast --num-workers 2              # Enable prefetching
  ./run.sh --target lion-test --optimizer lion         # Try Lion optimizer
  ./run.sh --target rope --pos-emb-type rope          # Rotary position embeddings
  ./run.sh --target flash --attention-type flash       # Flash Attention
  ./run.sh --target amp --mixed-precision bf16         # Mixed precision training
  ./run.sh --target accum --grad-accum-steps 4         # Gradient accumulation
  ./run.sh --test --target quick-check                # Test mode in custom dirs
  ./run.sh --profile                                  # Profile and exit
  ./run.sh --distributed --nproc 2                    # Local distributed (2 workers)
  ./run.sh -i                                         # Interactive guided setup
  ./run.sh -i --test                                  # Interactive with test pre-selected
  ./run.sh --mock --test                              # Dry run: show what would happen
  ./run.sh --mock --target exp1 --dropout 0.2         # Validate config without running
  ./run.sh -i --mock                                  # Interactive setup, simulated output
  ./run.sh                                            # Full default training

See docs/experiments.md for full experiment tracker and status.
HELPEOF
}

# --- Parse key arguments (save all for pass-through) ---
ALL_ARGS=("$@")
TARGET=""
TEST=""
DISTRIBUTED=""
NODES=""
NPROC="1"
SSH_USER=""
SYNC_CODE=""
SYNC_DATA=""
INTERACTIVE=""
MOCK=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) show_help; exit 0 ;;
        --test) TEST="1"; shift ;;
        --mock) MOCK="1"; shift ;;
        --target)
            if [[ -z "$2" || "$2" == --* ]]; then
                echo "Error: --target requires a name argument"
                exit 1
            fi
            TARGET="$2"; shift 2
            ;;
        --distributed) DISTRIBUTED="1"; shift ;;
        --nodes)
            if [[ -z "$2" || "$2" == --* ]]; then
                echo "Error: --nodes requires addresses"
                exit 1
            fi
            NODES="$2"; DISTRIBUTED="1"; shift 2
            ;;
        --nproc)
            NPROC="$2"; shift 2
            ;;
        --ssh-user)
            SSH_USER="$2"; shift 2
            ;;
        --sync-code) SYNC_CODE="1"; shift ;;
        --sync-data) SYNC_DATA="1"; shift ;;
        -i) INTERACTIVE="1"; shift ;;
        *) shift ;;
    esac
done

# --- Interactive mode: delegate to Python script ---
if [ -n "$INTERACTIVE" ]; then
    python scripts/interactive_run.py "${ALL_ARGS[@]}"
    exit $?
fi

# --- Mock mode: delegate to Python script (non-interactive dry run) ---
if [ -n "$MOCK" ]; then
    python scripts/interactive_run.py --mock "${ALL_ARGS[@]}"
    exit $?
fi

# --- Determine directories ---
if [ -n "$TARGET" ]; then
    RAW_DIR="data/${TARGET}-raw"
    PROC_DIR="data/${TARGET}-processed"
    TOK_DIR="data/${TARGET}-tokenizer"
    CKPT_DIR="${TARGET}-checkpoints"
    LOG_DIR="${TARGET}-logs"
elif [ -n "$TEST" ]; then
    RAW_DIR="data/test-raw"
    PROC_DIR="data/test-processed"
    TOK_DIR="data/test-tokenizer"
    CKPT_DIR="checkpoints-test"
    LOG_DIR="logs-test"
else
    RAW_DIR="data/raw"
    PROC_DIR="data/processed"
    TOK_DIR="data/tokenizer"
    CKPT_DIR="checkpoints"
    LOG_DIR="logs"
fi

# --- Build pipeline args (ALL_ARGS minus distributed-only flags) ---
PIPELINE_ARGS=()
_SKIP_NEXT=""
for arg in "${ALL_ARGS[@]}"; do
    if [ -n "$_SKIP_NEXT" ]; then _SKIP_NEXT=""; continue; fi
    case "$arg" in
        --distributed|--sync-code|--sync-data|-i|--mock) continue ;;
        --nodes|--nproc|--ssh-user) _SKIP_NEXT="1"; continue ;;
        *) PIPELINE_ARGS+=("$arg") ;;
    esac
done

# --- Banners ---
if [ -n "$DISTRIBUTED" ]; then
    echo ""
    echo "==========================================="
    echo "  DISTRIBUTED MODE"
    echo "  Nodes: ${NODES:-localhost}"
    echo "  Procs per node: $NPROC"
    echo "==========================================="
    echo ""
fi

if [ -n "$TEST" ]; then
    echo ""
    echo "==========================================="
    echo "  TEST MODE — synthetic data, tiny model"
    echo "==========================================="
    echo ""
fi

if [ -n "$TARGET" ]; then
    echo ""
    echo "==========================================="
    echo "  TARGET: $TARGET"
    echo "  Dirs: data/${TARGET}-{raw,processed,tokenizer}"
    echo "        ${TARGET}-{checkpoints,logs}"
    echo "==========================================="
    echo ""

    # Check for existing target directories
    FOUND=0
    for dir in "$RAW_DIR" "$PROC_DIR" "$TOK_DIR" "$CKPT_DIR" "$LOG_DIR"; do
        if [ -d "$dir" ]; then
            echo "  Found: $dir"
            FOUND=1
        fi
    done

    if [ "$FOUND" = "1" ]; then
        echo ""
        read -p "Continue with existing data (c), overwrite (o), or cancel (x)? " choice
        case "$choice" in
            o|O)
                for dir in "$RAW_DIR" "$PROC_DIR" "$TOK_DIR" "$CKPT_DIR" "$LOG_DIR"; do
                    [ -d "$dir" ] && rm -rf "$dir"
                done
                echo "Cleared existing data."
                ;;
            c|C) echo "Continuing with existing data." ;;
            *) echo "Cancelled."; exit 0 ;;
        esac
        echo ""
    fi
fi

# --- Print active config ---
echo "=== Configuration ==="
echo "  raw=$RAW_DIR  processed=$PROC_DIR"
echo "  checkpoints=$CKPT_DIR  logs=$LOG_DIR"

# Show non-default overrides
OVERRIDES=""
SKIP_NEXT_OVR=""
for arg in "${ALL_ARGS[@]}"; do
    if [ -n "$SKIP_NEXT_OVR" ]; then SKIP_NEXT_OVR=""; continue; fi
    case "$arg" in
        --test|--target|--distributed|--sync-code|--sync-data|-i|--mock) continue ;;
        --nodes|--nproc|--ssh-user) SKIP_NEXT_OVR="1"; continue ;;
        "$TARGET") continue ;;
        *) OVERRIDES="$OVERRIDES $arg" ;;
    esac
done
if [ -n "$OVERRIDES" ]; then
    echo "  Overrides:$OVERRIDES"
fi
echo ""

# --- Step checks ---
step1_done() {
    python -c "import torch, tokenizers, numpy, tqdm, requests, matplotlib" 2>/dev/null
}

step2a_done() {
    [ -f "$RAW_DIR/TinyStoriesV2-GPT4-train.txt" ] && [ -f "$RAW_DIR/TinyStoriesV2-GPT4-valid.txt" ]
}

step2b_done() {
    [ -f "$PROC_DIR/train.npy" ] && [ -f "$PROC_DIR/valid.npy" ] && \
    [ -f "$PROC_DIR/test.npy" ] && [ -f "$TOK_DIR/tokenizer.json" ]
}

step4_done() {
    if [ -n "$TARGET" ]; then
        # For custom targets, let the trainer handle resume logic
        false
    elif [ -n "$TEST" ]; then
        ls ${CKPT_DIR}/step_000020_*.pt >/dev/null 2>&1
    else
        ls ${CKPT_DIR}/step_010000_*.pt >/dev/null 2>&1
    fi
}

# --- Run pipeline, skipping completed steps ---
echo "=== Checking pipeline state ==="

if step1_done; then
    echo "[SKIP] Step 1: Setup already complete"
else
    echo ""
    echo "=== Step 1: Check Setup ==="
    python scripts/check_setup.py
fi

if step2a_done; then
    echo "[SKIP] Step 2a: Data already downloaded"
else
    echo ""
    echo "=== Step 2a: Download Data ==="
    python scripts/download_data.py "${PIPELINE_ARGS[@]}"
fi

if step2b_done; then
    echo "[SKIP] Step 2b: Data already prepared"
else
    echo ""
    echo "=== Step 2b: Prepare Data (Tokenize & Encode) ==="
    python scripts/prepare_data.py "${PIPELINE_ARGS[@]}"
fi

if step4_done; then
    echo "[SKIP] Step 3&4: Model already trained"
else
    echo ""
    echo "=== Step 3 & 4: Train Model ==="
    if [ -n "$DISTRIBUTED" ]; then
        # Build distributed orchestrator args
        DIST_ARGS=("--nproc" "$NPROC")
        [ -n "$NODES" ] && DIST_ARGS+=("--nodes" "$NODES")
        [ -n "$SSH_USER" ] && DIST_ARGS+=("--ssh-user" "$SSH_USER")
        [ -n "$SYNC_CODE" ] && DIST_ARGS+=("--sync-code")
        [ -n "$SYNC_DATA" ] && DIST_ARGS+=("--sync-data")
        python scripts/distributed_run.py "${DIST_ARGS[@]}" -- "${PIPELINE_ARGS[@]}"
    else
        python scripts/train.py "${PIPELINE_ARGS[@]}"
    fi
fi

echo ""
echo "=== Step 5: Evaluate & Generate ==="
python scripts/evaluate.py "${PIPELINE_ARGS[@]}"

echo ""
if [ -n "$TEST" ]; then
    echo "Test run complete! All pipeline stages validated."
elif [ -n "$TARGET" ]; then
    echo "Experiment '$TARGET' complete!"
    echo "  Checkpoints: $CKPT_DIR/"
    echo "  Logs: $LOG_DIR/"
    echo ""
    echo "To chat with this model:"
    echo "  python scripts/chat.py --checkpoint \$(ls -t $CKPT_DIR/*.pt | head -1)"
else
    echo "Done! Check checkpoints/ for saved models and logs/ for training logs."
    echo ""
    echo "To chat with your model interactively:"
    echo "  python scripts/chat.py"
fi
