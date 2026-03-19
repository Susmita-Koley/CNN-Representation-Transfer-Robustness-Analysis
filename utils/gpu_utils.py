"""
utils/gpu_utils.py
─────────────────────────────────────────────────────────────
GPU detection, enforcement, and mixed-precision (AMP) helpers.
"""

import logging
import os
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def get_device(device_str: str = "cuda") -> torch.device:
    """Resolve device string, with explicit warnings if CUDA is unavailable.

    Args:
        device_str: 'cuda' | 'cpu' | 'mps' | 'auto'

    Returns:
        torch.device

    Raises:
        SystemExit: If device_str='cuda' and CUDA is not available.
    """
    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
            logger.warning("No GPU found. Falling back to CPU (will be slow).")
        return device

    if device_str == "cuda":
        if not torch.cuda.is_available():
            logger.error(
                "CUDA requested but torch.cuda.is_available() = False.\n"
                "  → Ensure PyTorch is installed with CUDA: "
                "pip install torch torchvision torchaudio "
                "--index-url https://download.pytorch.org/whl/cu121\n"
                "  → Check CUDA driver: nvidia-smi\n"
                "  → Fallback: pass --device cpu to any scenario script."
            )
            raise SystemExit(1)
        return torch.device("cuda")

    if device_str == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            logger.warning("MPS not available. Falling back to CPU.")
            return torch.device("cpu")
        return torch.device("mps")

    return torch.device("cpu")


def print_gpu_info() -> None:
    """Log detailed GPU information to the console."""
    if not torch.cuda.is_available():
        logger.info("CUDA: Not available.")
        return

    n = torch.cuda.device_count()
    logger.info("CUDA available: %d device(s)", n)
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        vram_mb = props.total_memory / 1024 ** 2
        logger.info(
            "  GPU %d: %s  |  VRAM: %.0f MB  |  CUDA Capability: %d.%d",
            i, props.name, vram_mb, props.major, props.minor,
        )
    logger.info("  PyTorch CUDA version: %s", torch.version.cuda)


def get_vram_usage(device: torch.device) -> Tuple[float, float]:
    """Return (used_MB, total_MB) for the given CUDA device."""
    if device.type != "cuda":
        return 0.0, 0.0
    used = torch.cuda.memory_allocated(device) / 1024 ** 2
    total = torch.cuda.get_device_properties(device).total_memory / 1024 ** 2
    return used, total


def get_scenario_dirs(results_root: str, scenario_num: int, model_name: str) -> dict:
    """Build per-scenario, per-model directory paths and create them.

    Directory layout:
        results/
          scenario{N}/
            {model_name}/
              checkpoints/
              logs/
              metrics/
              plots/

    Args:
        results_root:  Root results directory (e.g. 'results').
        scenario_num:  Scenario number (1–5).
        model_name:    Model name string.

    Returns:
        Dict with keys: base, checkpoints, logs, metrics, plots, report.
    """
    base = os.path.join(results_root, f"scenario{scenario_num}", model_name)
    dirs = {
        "base":        base,
        "checkpoints": os.path.join(base, "checkpoints"),
        "logs":        os.path.join(base, "logs"),
        "metrics":     os.path.join(base, "metrics"),
        "plots":       os.path.join(base, "plots"),
        "report":      os.path.join(results_root, f"scenario{scenario_num}", "report"),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)
    return dirs
