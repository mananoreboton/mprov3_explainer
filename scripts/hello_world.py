#!/usr/bin/env python3
"""Temporary hello-world script: prints a greeting and confirms PyTorch is available."""

def main() -> None:
    print("Hello, world!")
    import torch
    print(f"PyTorch {torch.__version__} available. CUDA: {torch.cuda.is_available()}.")

if __name__ == "__main__":
    main()
