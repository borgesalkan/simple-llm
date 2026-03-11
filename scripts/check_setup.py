#!/usr/bin/env python3
"""Verify that the environment is correctly set up."""

import sys


def check_python():
    v = sys.version_info
    print(f"Python: {v.major}.{v.minor}.{v.micro}", end=" ")
    if v.major == 3 and v.minor >= 10:
        print("OK")
    else:
        print("WARNING: Python 3.10+ recommended")


def check_torch():
    try:
        import torch
        print(f"PyTorch: {torch.__version__}", end=" ")

        if torch.backends.mps.is_available():
            print("(MPS available)")
            x = torch.ones(2, device="mps")
            print(f"  MPS test: {x + x} OK")
        else:
            print("(MPS NOT available - will use CPU)")
    except ImportError:
        print("PyTorch: NOT INSTALLED")


def check_tokenizers():
    try:
        import tokenizers
        print(f"Tokenizers: {tokenizers.__version__} OK")
    except ImportError:
        print("Tokenizers: NOT INSTALLED")


def check_other():
    for name in ["numpy", "tqdm", "requests", "matplotlib"]:
        try:
            mod = __import__(name)
            ver = getattr(mod, "__version__", "unknown")
            print(f"{name}: {ver} OK")
        except ImportError:
            print(f"{name}: NOT INSTALLED")


def main():
    print("=" * 40)
    print("simple-llm Environment Check")
    print("=" * 40)
    check_python()
    check_torch()
    check_tokenizers()
    check_other()
    print("=" * 40)
    print("Setup check complete.")


if __name__ == "__main__":
    main()
