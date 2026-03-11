#!/usr/bin/env python3
"""Interactive prompt session with the trained model.

Loads the best checkpoint into memory and waits for your prompts.

Usage:
  python scripts/chat.py                          # auto-loads best checkpoint
  python scripts/chat.py --checkpoint path/to.pt  # specific checkpoint
  python scripts/chat.py --temperature 0.5        # override temperature

Commands while chatting:
  /temp 0.5    - change temperature
  /topk 30     - change top-k
  /tokens 100  - change max tokens
  /quit        - exit
"""

import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tokenizers import Tokenizer
from configs.model_config import ModelConfig, DataConfig
from src.model.transformer import GPT


def find_best_checkpoint(ckpt_dir="checkpoints"):
    files = [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
    if not files:
        return None
    best = min(files, key=lambda f: float(f.split("_loss_")[1].replace(".pt", "")))
    return os.path.join(ckpt_dir, best)


def main():
    parser = argparse.ArgumentParser(description="Interactive chat with trained model")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=200)
    args = parser.parse_args()

    model_config = ModelConfig()
    data_config = DataConfig()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Load model
    ckpt_path = args.checkpoint or find_best_checkpoint()
    if ckpt_path is None:
        print("Error: No checkpoint found. Train the model first.")
        sys.exit(1)

    print(f"Loading model from {ckpt_path}...")
    model = GPT(model_config)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    step = ckpt.get("step", "?")
    val_loss = ckpt.get("val_loss", "?")
    print(f"  Step: {step}, Val loss: {val_loss}")
    print(f"  Parameters: {model.count_parameters():,}")
    print(f"  Device: {device}")

    # Load tokenizer
    tokenizer_path = os.path.join(data_config.tokenizer_dir, "tokenizer.json")
    if not os.path.exists(tokenizer_path):
        print(f"Error: Tokenizer not found at {tokenizer_path}")
        sys.exit(1)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    eos_id = tokenizer.token_to_id("<eos>")

    # Settings
    temperature = args.temperature
    top_k = args.top_k
    max_tokens = args.max_tokens

    print(f"\nModel loaded and ready!")
    print(f"Settings: temperature={temperature}, top_k={top_k}, max_tokens={max_tokens}")
    print(f"Commands: /temp N, /topk N, /tokens N, /quit")
    print("-" * 50)

    while True:
        try:
            prompt = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not prompt:
            continue

        # Handle commands
        if prompt.startswith("/"):
            parts = prompt.split()
            cmd = parts[0]
            if cmd == "/quit":
                print("Bye!")
                break
            elif cmd == "/temp" and len(parts) == 2:
                temperature = float(parts[1])
                print(f"  Temperature set to {temperature}")
            elif cmd == "/topk" and len(parts) == 2:
                top_k = int(parts[1])
                print(f"  Top-k set to {top_k}")
            elif cmd == "/tokens" and len(parts) == 2:
                max_tokens = int(parts[1])
                print(f"  Max tokens set to {max_tokens}")
            else:
                print("  Unknown command. Use /temp N, /topk N, /tokens N, /quit")
            continue

        # Encode and generate
        encoded = tokenizer.encode(prompt)
        input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids, max_new_tokens=max_tokens,
                temperature=temperature, top_k=top_k,
            )

        # Decode, truncate at EOS
        token_list = output_ids[0].tolist()
        if eos_id in token_list[len(encoded.ids):]:
            eos_pos = token_list.index(eos_id, len(encoded.ids))
            token_list = token_list[:eos_pos]

        text = tokenizer.decode(token_list)
        print(f"\nModel> {text}")


if __name__ == "__main__":
    main()
