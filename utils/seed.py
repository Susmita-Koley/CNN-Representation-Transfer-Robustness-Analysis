"""
utils/seed.py
─────────────────────────────────────────────────────────────
Global seed utilities for reproducibility.
Sets seeds for: random, numpy, torch (CPU + CUDA).
"""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set global random seeds for full reproducibility.

    Args:
        seed: Integer seed value. Default: 42.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Ensure deterministic CUDA operations (may slow down training slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str: str = "auto") -> torch.device:
    """Resolve device string to a torch.device.

    Args:
        device_str: One of 'auto', 'cuda', 'mps', 'cpu'.

    Returns:
        torch.device
    """
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device_str)
