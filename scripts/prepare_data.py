#!/usr/bin/env python3
"""Prepare data for training: train tokenizer and encode dataset.

This script:
1. Trains a BPE tokenizer on the training data (vocab_size=3000)
2. Encodes training and validation data into token IDs
3. Splits 10% of training data as a held-out test set
4. Saves everything as memory-mapped numpy arrays for efficient loading

Run download_data.py first to get the raw data.
"""

import os
import sys
import argparse
import numpy as np
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.model_config import get_configs, add_experiment_args, args_to_overrides


def train_tokenizer(train_path: str, save_dir: str, vocab_size: int, tokenizer_type: str = "bpe"):
    """Train a tokenizer on the training data.

    Supports: bpe (default), unigram, byte (byte-level, no merges).
    """
    from tokenizers import Tokenizer
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.processors import ByteLevel as ByteLevelProcessor
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder

    special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]

    if tokenizer_type == "byte":
        # Byte-level: 256 byte tokens + 4 special = 260 vocab, no merges
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer
        vocab_size = 260
        print(f"Training byte-level tokenizer (vocab_size={vocab_size}, no merges)...")
        tokenizer = Tokenizer(BPE(unk_token="<unk>"))
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            show_progress=True,
        )
    elif tokenizer_type == "unigram":
        from tokenizers.models import Unigram
        from tokenizers.trainers import UnigramTrainer
        print(f"Training Unigram tokenizer (vocab_size={vocab_size})...")
        tokenizer = Tokenizer(Unigram())
        trainer = UnigramTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            show_progress=True,
        )
    else:
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer
        print(f"Training BPE tokenizer (vocab_size={vocab_size})...")
        tokenizer = Tokenizer(BPE(unk_token="<unk>"))
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            show_progress=True,
        )

    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.post_processor = ByteLevelProcessor(trim_offsets=False)
    tokenizer.decoder = ByteLevelDecoder()

    print(f"  Training file: {train_path}")
    tokenizer.train([train_path], trainer)

    os.makedirs(save_dir, exist_ok=True)
    tokenizer_path = os.path.join(save_dir, "tokenizer.json")
    tokenizer.save(tokenizer_path)
    print(f"  Tokenizer saved to: {tokenizer_path}")
    print(f"  Final vocab size: {tokenizer.get_vocab_size()}")

    return tokenizer


def encode_file(tokenizer, file_path: str, block_size: int = 256):
    """Encode a text file into token ID sequences."""
    print(f"  Encoding: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Split into stories (separated by <|endoftext|> or double newlines)
    stories = text.split("<|endoftext|>")
    stories = [s.strip() for s in stories if s.strip()]

    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")

    all_tokens = []
    for story in tqdm(stories, desc="Tokenizing stories"):
        encoded = tokenizer.encode(story)
        tokens = [bos_id] + encoded.ids + [eos_id]
        all_tokens.extend(tokens)

    print(f"  Total tokens: {len(all_tokens):,}")
    return np.array(all_tokens, dtype=np.uint16)


def main():
    parser = argparse.ArgumentParser(description="Prepare data for training")
    add_experiment_args(parser)
    args = parser.parse_args()

    _, _, config = get_configs(test=args.test, target=args.target, **args_to_overrides(args))

    train_path = os.path.join(config.raw_dir, config.train_file)
    valid_path = os.path.join(config.raw_dir, config.valid_file)

    # Check that raw data exists
    for path in [train_path, valid_path]:
        if not os.path.exists(path):
            print(f"Error: {path} not found. Run download_data.py first.")
            sys.exit(1)

    # Step 1: Train tokenizer
    tokenizer = train_tokenizer(
        train_path, config.tokenizer_dir, config.vocab_size,
        tokenizer_type=config.tokenizer_type,
    )

    # Step 2: Encode datasets
    os.makedirs(config.processed_dir, exist_ok=True)

    print("\nEncoding training data...")
    train_tokens = encode_file(tokenizer, train_path)

    print("\nEncoding validation data...")
    valid_tokens = encode_file(tokenizer, valid_path)

    # Step 3: Split test set from training data (10%)
    n_test = int(len(train_tokens) * config.test_split)
    # Shuffle before splitting to avoid ordering bias
    rng = np.random.default_rng(seed=42)
    indices = rng.permutation(len(train_tokens) // 256)  # Shuffle at block level
    block_indices = np.concatenate([
        np.arange(i * 256, min((i + 1) * 256, len(train_tokens)))
        for i in indices
    ])
    train_tokens_shuffled = train_tokens[block_indices[:len(train_tokens) - n_test]]
    test_tokens = train_tokens[block_indices[len(train_tokens) - n_test:]]

    # Step 4: Save as memory-mapped files
    for name, tokens in [
        ("train", train_tokens_shuffled),
        ("valid", valid_tokens),
        ("test", test_tokens),
    ]:
        path = os.path.join(config.processed_dir, f"{name}.npy")
        np.save(path, tokens)
        print(f"  Saved {name}: {path} ({len(tokens):,} tokens)")

    print("\nData preparation complete!")
    print(f"  Tokenizer: {config.tokenizer_dir}/tokenizer.json")
    print(f"  Train tokens: {len(train_tokens_shuffled):,}")
    print(f"  Valid tokens: {len(valid_tokens):,}")
    print(f"  Test tokens:  {len(test_tokens):,}")
    print("\nNext step: Build the model (Step 3)")


if __name__ == "__main__":
    main()
