#!/usr/bin/env python3
"""Evaluate a trained model: compute metrics and generate sample stories.

Usage:
  python scripts/evaluate.py                          # auto-finds best checkpoint
  python scripts/evaluate.py --checkpoint path/to.pt  # specific checkpoint
  python scripts/evaluate.py --generate-only           # skip metrics, just generate
"""

import os
import sys
import argparse
import math
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tokenizers import Tokenizer
from configs.model_config import get_configs, add_experiment_args, args_to_overrides
from src.model.transformer import GPT
from src.evaluation.metrics import evaluate_all
from src.evaluation.generate import generate_stories, print_generation_results


def find_best_checkpoint(ckpt_dir):
    """Find the checkpoint with the lowest validation loss."""
    files = [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
    if not files:
        return None
    best = min(files, key=lambda f: float(f.split("_loss_")[1].replace(".pt", "")))
    return os.path.join(ckpt_dir, best)


def load_model(checkpoint_path, model_config, device, use_ema=False):
    """Load model from checkpoint, optionally using EMA weights."""
    model = GPT(model_config)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if use_ema and "ema_state_dict" in ckpt:
        # Load EMA shadow weights into model
        ema_state = ckpt["ema_state_dict"]
        model_state = ckpt["model_state_dict"]
        for key in ema_state:
            if key in model_state:
                model_state[key] = ema_state[key]
        model.load_state_dict(model_state)
        print("(Using EMA weights)")
    else:
        model.load_state_dict(ckpt["model_state_dict"])

    model.to(device)
    model.eval()
    step = ckpt.get("step", "?")
    val_loss = ckpt.get("val_loss", "?")
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"  Step: {step}, Val loss: {val_loss}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint")
    parser.add_argument("--generate-only", action="store_true", help="Skip metrics")
    parser.add_argument("--num-per-prompt", type=int, default=3, help="Generations per prompt per temperature")
    parser.add_argument("--max-tokens", type=int, default=200, help="Max tokens to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--quantize-int8", action="store_true",
                        help="Apply INT8 quantization before evaluation (smaller, faster inference)")
    add_experiment_args(parser)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    model_config, training_config, data_config = get_configs(
        test=args.test, target=args.target, **args_to_overrides(args)
    )

    # Device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # Load checkpoint
    ckpt_path = args.checkpoint or find_best_checkpoint(training_config.checkpoint_dir)
    if ckpt_path is None:
        print("Error: No checkpoint found. Train the model first.")
        sys.exit(1)

    model = load_model(ckpt_path, model_config, device, use_ema=training_config.ema)
    print(f"Parameters: {model.count_parameters():,}")

    # INT8 quantization for smaller/faster inference (requires CPU)
    if args.quantize_int8:
        print("Applying INT8 dynamic quantization (CPU)...")
        model = model.cpu()
        device = torch.device("cpu")
        orig_size = sum(p.numel() * p.element_size() for p in model.parameters())
        model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        quant_size = sum(
            p.numel() * p.element_size() for p in model.parameters()
            if hasattr(p, 'element_size')
        )
        print(f"  Model size: ~{quant_size / 1e6:.1f}MB (was ~{orig_size / 1e6:.1f}MB)")

    # Test mode: fewer batches, fewer generations
    max_batches = 2 if args.test else None

    # --- Metrics ---
    if not args.generate_only:
        test_path = os.path.join(data_config.processed_dir, "test.npy")
        valid_path = os.path.join(data_config.processed_dir, "valid.npy")

        print("\n" + "=" * 60)
        print("EVALUATION METRICS")
        print("=" * 60)

        # Validation set (single-pass: loss + perplexity + accuracy)
        if os.path.exists(valid_path):
            val_loss, val_ppl, val_acc = evaluate_all(
                model, valid_path, model_config.block_size,
                training_config.batch_size, device,
                max_batches=max_batches,
            )
            print(f"\nValidation:")
            print(f"  Loss:       {val_loss:.4f}")
            print(f"  Perplexity: {val_ppl:.2f}")
            print(f"  Accuracy:   {val_acc:.2%}")

        # Test set (held-out, evaluated once — single-pass)
        if os.path.exists(test_path):
            test_loss, test_ppl, test_acc = evaluate_all(
                model, test_path, model_config.block_size,
                training_config.batch_size, device,
                max_batches=max_batches,
            )
            print(f"\nTest (held-out):")
            print(f"  Loss:       {test_loss:.4f}")
            print(f"  Perplexity: {test_ppl:.2f}")
            print(f"  Accuracy:   {test_acc:.2%}")

    # --- Generation ---
    print("\n" + "=" * 60)
    print("STORY GENERATION")
    print("=" * 60)

    tokenizer_path = os.path.join(data_config.tokenizer_dir, "tokenizer.json")
    if not os.path.exists(tokenizer_path):
        print(f"Error: Tokenizer not found at {tokenizer_path}")
        sys.exit(1)

    tokenizer = Tokenizer.from_file(tokenizer_path)

    if args.test:
        temperatures = (0.7,)
        num_per_prompt = 1
        prompts = ["Once upon a time", "The little dog"]
    else:
        temperatures = (0.3, 0.7, 0.9)
        num_per_prompt = args.num_per_prompt
        prompts = None  # use defaults

    results = generate_stories(
        model, tokenizer, prompts=prompts, device=device,
        temperatures=temperatures,
        top_k=50, max_new_tokens=args.max_tokens,
        num_per_prompt=num_per_prompt,
        seed=args.seed,
    )

    print_generation_results(results)

    # --- Qualitative summary ---
    if not args.test:
        print("\n" + "=" * 60)
        print("QUALITATIVE CHECKLIST (manual review)")
        print("=" * 60)
        print("  [ ] Coherence:  Do stories stay on topic?")
        print("  [ ] Grammar:    Are sentences well-formed?")
        print("  [ ] Repetition: Does the model get stuck in loops?")
        print("  [ ] Vocabulary: Is word usage varied?")
        print("  [ ] Temperature effect: Does 0.3 feel focused, 0.9 creative?")


if __name__ == "__main__":
    main()
