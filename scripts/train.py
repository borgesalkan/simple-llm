#!/usr/bin/env python3
"""Train the GPT model on prepared data.

Prerequisites:
  - Run download_data.py and prepare_data.py first
  - Expects data/processed/{train,valid}.npy to exist
"""

import os
import sys
import argparse
import torch

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.model_config import get_configs, add_experiment_args, args_to_overrides
from src.model.transformer import GPT
from src.training.trainer import Trainer
from src.training.distributed import is_distributed_env, is_main_rank


def main():
    parser = argparse.ArgumentParser(description="Train the GPT model")
    add_experiment_args(parser)
    args = parser.parse_args()

    # Set seed for reproducibility
    rank = int(os.environ.get("RANK", 0))
    torch.manual_seed(42 + rank)  # Different seed per rank for data diversity

    # Load configs
    model_config, training_config, data_config = get_configs(
        test=args.test, target=args.target, **args_to_overrides(args)
    )

    # Verify data exists
    for split in ["train", "valid"]:
        path = os.path.join(data_config.processed_dir, f"{split}.npy")
        if not os.path.exists(path):
            if is_main_rank(rank):
                print(f"Error: {path} not found. Run download_data.py and prepare_data.py first.")
            sys.exit(1)

    # Create model
    if is_main_rank(rank):
        print("Building model...")
    model = GPT(model_config)
    if is_main_rank(rank):
        print(f"Parameters: {model.count_parameters():,}")

    # Create logs directory
    if is_main_rank(rank):
        os.makedirs(training_config.log_dir, exist_ok=True)

    # Train
    trainer = Trainer(model, model_config, training_config, data_config)

    if training_config.profile:
        trainer.profile()
        return

    trainer.train()


if __name__ == "__main__":
    main()
