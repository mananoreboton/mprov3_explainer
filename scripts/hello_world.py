#!/usr/bin/env python3
"""Temporary hello-world script: prints a greeting and confirms PyTorch + MPS (M3 Pro) support."""

import torch

from mprov3_explainer import get_device


def main() -> None:
    print("Hello, world!")
    print(f"PyTorch {torch.__version__}")
    print(f"  CUDA:  {torch.cuda.is_available()}")
    print(f"  MPS:   {torch.backends.mps.is_available()} (Apple Silicon / M3 Pro)")
    device = get_device()
    print(f"  Device: {device}")
    # Quick sanity check: run a tiny op on the selected device
    x = torch.randn(3, 3, device=device)
    y = x @ x.T
    print(f"  Test tensor op on {device}: shape {y.shape}, dtype {y.dtype}")


if __name__ == "__main__":
    main()
