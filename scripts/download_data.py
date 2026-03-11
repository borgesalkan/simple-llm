#!/usr/bin/env python3
"""Download TinyStories dataset for training.

Downloads:
  - TinyStoriesV2-GPT4-train.txt (~2.6GB)
  - TinyStoriesV2-GPT4-valid.txt

Files are saved to data/raw/
"""

import os
import sys
import argparse
import random
import requests
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.model_config import get_configs, add_experiment_args, args_to_overrides

# HuggingFace dataset URLs for TinyStories
URLS = {
    "TinyStoriesV2-GPT4-train.txt": (
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
        "TinyStoriesV2-GPT4-train.txt"
    ),
    "TinyStoriesV2-GPT4-valid.txt": (
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
        "TinyStoriesV2-GPT4-valid.txt"
    ),
}


def download_file(url: str, dest: str):
    """Download a file with progress bar."""
    if os.path.exists(dest):
        print(f"  Already exists: {dest}")
        return

    print(f"  Downloading: {url}")
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=os.path.basename(dest)
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))

    print(f"  Saved: {dest}")


def generate_synthetic_data(raw_dir: str, train_file: str, valid_file: str):
    """Generate small synthetic stories for test mode (no network required)."""
    os.makedirs(raw_dir, exist_ok=True)

    names = ["Lily", "Tom", "Sam", "Mia", "Ben", "Emma", "Max", "Zoe"]
    animals = ["cat", "dog", "bird", "fish", "rabbit", "turtle", "frog", "bear"]
    places = ["park", "garden", "forest", "beach", "house", "school", "hill", "pond"]
    actions = ["played", "ran", "jumped", "walked", "danced", "sang", "laughed", "smiled"]
    objects = ["ball", "toy", "book", "flower", "stone", "stick", "leaf", "star"]

    rng = random.Random(42)

    def make_story():
        name = rng.choice(names)
        animal = rng.choice(animals)
        place = rng.choice(places)
        action = rng.choice(actions)
        obj = rng.choice(objects)
        return (
            f"Once upon a time, {name} went to the {place}. "
            f"{name} saw a little {animal} near a {obj}. "
            f"The {animal} {action} around happily. "
            f"{name} {action} too and they became good friends. "
            f"It was a wonderful day at the {place}."
        )

    # Generate 100 train stories and 20 valid stories
    train_path = os.path.join(raw_dir, train_file)
    valid_path = os.path.join(raw_dir, valid_file)

    for path, count in [(train_path, 100), (valid_path, 20)]:
        stories = [make_story() for _ in range(count)]
        with open(path, "w", encoding="utf-8") as f:
            f.write("<|endoftext|>".join(stories))
        print(f"  Generated {count} synthetic stories: {path}")


def main():
    parser = argparse.ArgumentParser(description="Download or generate training data")
    add_experiment_args(parser)
    args = parser.parse_args()

    _, _, data_config = get_configs(test=args.test, target=args.target, **args_to_overrides(args))

    if args.test:
        print("Generating synthetic test data...")
        generate_synthetic_data(
            data_config.raw_dir, data_config.train_file, data_config.valid_file
        )
    else:
        os.makedirs(data_config.raw_dir, exist_ok=True)
        print("Downloading TinyStories dataset...")
        print(f"Destination: {data_config.raw_dir}/\n")
        for filename, url in URLS.items():
            dest = os.path.join(data_config.raw_dir, filename)
            download_file(url, dest)

    print("\nDone!")
    print("\nNext step: python scripts/prepare_data.py")


if __name__ == "__main__":
    main()
