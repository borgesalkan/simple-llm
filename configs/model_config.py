"""Model, training, and data configuration with full experiment support.

All experiment parameters are configurable via CLI flags (see run.sh --help).
"""

from dataclasses import dataclass, fields


@dataclass
class ModelConfig:
    vocab_size: int = 3000
    d_model: int = 256
    n_layers: int = 6
    n_head: int = 8
    block_size: int = 256
    dropout: float = 0.1
    bias: bool = False
    # Architecture variants
    attention_type: str = "standard"  # standard | flash | mqa
    pos_emb_type: str = "learned"  # learned | rope
    init_type: str = "gpt2"  # gpt2 | t_fixup


@dataclass
class TrainingConfig:
    batch_size: int = 64
    max_steps: int = 10_000
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 500
    eval_interval: int = 500
    save_interval: int = 1000
    log_interval: int = 100
    device: str = "mps"  # Apple Silicon GPU
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    # Data loading
    num_workers: int = 0
    # Optimizer
    optimizer: str = "adamw"  # adamw | lion
    label_smoothing: float = 0.0
    grad_accum_steps: int = 1
    grad_noise: float = 0.0
    # EMA
    ema: bool = False
    ema_decay: float = 0.999
    # Memory / precision
    grad_checkpoint: bool = False
    mixed_precision: str = "none"  # none | fp16 | bf16
    cpu_offload: bool = False
    # Logging
    tensorboard: bool = False
    profile: bool = False
    # Distributed
    distributed: bool = False
    nodes: str = ""  # comma-separated list of node addresses (e.g., "192.168.1.10,192.168.1.11")


@dataclass
class DataConfig:
    data_dir: str = "data"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    tokenizer_dir: str = "data/tokenizer"
    train_file: str = "TinyStoriesV2-GPT4-train.txt"
    valid_file: str = "TinyStoriesV2-GPT4-valid.txt"
    vocab_size: int = 3000
    test_split: float = 0.1  # 10% holdout from training data
    # Data pipeline experiments
    dynamic_batching: bool = False
    dataset_caching: bool = False
    tokenizer_type: str = "bpe"  # bpe | unigram | byte


def get_configs(test=False, target=None, **overrides):
    """Factory returning (ModelConfig, TrainingConfig, DataConfig).

    Args:
        test: Use tiny configs for fast pipeline validation.
        target: Directory prefix for experiment isolation (e.g., "exp1"
                creates exp1-raw/, exp1-checkpoints/, etc.).
        **overrides: Override any config field by name (e.g., dropout=0.2).
    """
    if test:
        model_config = ModelConfig(
            d_model=64, n_layers=2, n_head=4, block_size=64,
        )
        training_config = TrainingConfig(
            batch_size=8, max_steps=20, warmup_steps=5,
            eval_interval=10, save_interval=20, log_interval=5,
            checkpoint_dir="checkpoints-test", log_dir="logs-test",
        )
        data_config = DataConfig(
            raw_dir="data/test-raw",
            processed_dir="data/test-processed",
            tokenizer_dir="data/test-tokenizer",
        )
    else:
        model_config = ModelConfig()
        training_config = TrainingConfig()
        data_config = DataConfig()

    # Apply target prefix (overrides default dirs, including test dirs)
    if target:
        data_config.raw_dir = f"data/{target}-raw"
        data_config.processed_dir = f"data/{target}-processed"
        data_config.tokenizer_dir = f"data/{target}-tokenizer"
        training_config.checkpoint_dir = f"{target}-checkpoints"
        training_config.log_dir = f"{target}-logs"

    # Apply explicit overrides to whichever config owns the field
    model_fields = {f.name for f in fields(ModelConfig)}
    training_fields = {f.name for f in fields(TrainingConfig)}
    data_fields = {f.name for f in fields(DataConfig)}

    for key, value in overrides.items():
        if value is None:
            continue
        if key in model_fields:
            setattr(model_config, key, value)
        if key in training_fields:
            setattr(training_config, key, value)
        if key in data_fields:
            setattr(data_config, key, value)

    return model_config, training_config, data_config


def add_experiment_args(parser):
    """Add shared experiment arguments to any argparse parser."""
    parser.add_argument("--test", action="store_true",
                        help="Test mode: tiny model, synthetic data, fast validation")
    parser.add_argument("--target", type=str, default=None,
                        help="Target folder prefix for experiment isolation (e.g., exp1)")

    g = parser.add_argument_group("Model")
    g.add_argument("--d-model", type=int, default=None, help="Model dimension (default: 256)")
    g.add_argument("--n-layers", type=int, default=None, help="Transformer layers (default: 6)")
    g.add_argument("--n-head", type=int, default=None, help="Attention heads (default: 8)")
    g.add_argument("--block-size", type=int, default=None, help="Context window (default: 256)")
    g.add_argument("--dropout", type=float, default=None, help="Dropout rate (default: 0.1)")
    g.add_argument("--attention-type", type=str, default=None,
                    choices=["standard", "flash", "mqa"],
                    help="Attention variant (default: standard)")
    g.add_argument("--pos-emb-type", type=str, default=None,
                    choices=["learned", "rope"],
                    help="Position embedding type (default: learned)")
    g.add_argument("--init-type", type=str, default=None,
                    choices=["gpt2", "t_fixup"],
                    help="Weight initialization (default: gpt2)")

    g = parser.add_argument_group("Training")
    g.add_argument("--batch-size", type=int, default=None, help="Batch size (default: 64)")
    g.add_argument("--max-steps", type=int, default=None, help="Training steps (default: 10000)")
    g.add_argument("--learning-rate", type=float, default=None, help="Peak learning rate (default: 3e-4)")
    g.add_argument("--weight-decay", type=float, default=None, help="Weight decay (default: 0.1)")
    g.add_argument("--grad-clip", type=float, default=None, help="Gradient clip norm (default: 1.0)")
    g.add_argument("--warmup-steps", type=int, default=None, help="LR warmup steps (default: 500)")
    g.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default: 0)")
    g.add_argument("--label-smoothing", type=float, default=None, help="Label smoothing (default: 0.0)")
    g.add_argument("--optimizer", type=str, default=None, choices=["adamw", "lion"],
                    help="Optimizer (default: adamw)")
    g.add_argument("--grad-accum-steps", type=int, default=None,
                    help="Gradient accumulation steps (default: 1)")
    g.add_argument("--grad-noise", type=float, default=None, help="Gradient noise stddev (default: 0.0)")

    g = parser.add_argument_group("Experiments")
    g.add_argument("--ema", action="store_true", default=None,
                    help="Exponential moving average for evaluation")
    g.add_argument("--grad-checkpoint", action="store_true", default=None,
                    help="Gradient checkpointing (save memory, slower)")
    g.add_argument("--mixed-precision", type=str, default=None,
                    choices=["none", "fp16", "bf16"], help="Mixed precision training")
    g.add_argument("--cpu-offload", action="store_true", default=None,
                    help="Offload optimizer states to CPU")
    g.add_argument("--dynamic-batching", action="store_true", default=None,
                    help="Dynamic batching by sequence length")
    g.add_argument("--dataset-caching", action="store_true", default=None,
                    help="Cache dataset tensors in RAM")
    g.add_argument("--tensorboard", action="store_true", default=None,
                    help="TensorBoard logging")
    g.add_argument("--profile", action="store_true", default=None,
                    help="Profile a few training steps and exit")

    g = parser.add_argument_group("Distributed")
    g.add_argument("--distributed", action="store_true", default=None,
                    help="Enable distributed training/evaluation")
    g.add_argument("--nodes", type=str, default=None,
                    help="Comma-separated node addresses (e.g., '192.168.1.10,192.168.1.11')")

    g = parser.add_argument_group("Tokenizer")
    g.add_argument("--vocab-size", type=int, default=None, help="Vocabulary size (default: 3000)")
    g.add_argument("--tokenizer-type", type=str, default=None,
                    choices=["bpe", "unigram", "byte"], help="Tokenizer algorithm (default: bpe)")

    return parser


def args_to_overrides(args):
    """Convert parsed args to config overrides dict (non-None values only)."""
    keys = [
        "d_model", "n_layers", "n_head", "block_size", "dropout", "vocab_size",
        "attention_type", "pos_emb_type", "init_type",
        "batch_size", "max_steps", "learning_rate", "weight_decay", "grad_clip",
        "warmup_steps", "label_smoothing", "optimizer", "grad_accum_steps",
        "grad_noise", "num_workers", "ema", "grad_checkpoint", "mixed_precision",
        "cpu_offload", "dynamic_batching", "dataset_caching", "tokenizer_type",
        "tensorboard", "profile", "distributed", "nodes",
    ]
    return {k: getattr(args, k) for k in keys if getattr(args, k, None) is not None}
