"""Device selection: MPS (Apple Silicon / M3 Pro), CUDA, or CPU."""

import torch


def get_device() -> torch.device:
    """Prefer MPS (Metal) on Apple Silicon, then CUDA, then CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
