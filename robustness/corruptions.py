"""
robustness/corruptions.py
─────────────────────────────────────────────────────────────
Corruption transforms for robustness evaluation (Scenario 4).

All corruptions are implemented as torchvision-compatible
callables that operate on PIL Images (applied BEFORE ToTensor)
or on Tensors (applied AFTER ToTensor).

Corruptions:
  GaussianNoise   – additive Gaussian noise (σ configurable)
  MotionBlur      – box-filter approximation of motion blur
  BrightnessShift – additive brightness offset on pixel values
"""

import math
import random
from typing import Union

import torch
import numpy as np
from PIL import Image, ImageFilter
import torchvision.transforms.functional as TF
from torchvision import transforms


# ── Gaussian Noise ─────────────────────────────────────────────

class GaussianNoise:
    """Add Gaussian noise to a tensor image in [0, 1].

    Applied AFTER ToTensor (expects float tensor).

    Args:
        sigma: Standard deviation of the noise. E.g. 0.05, 0.1, 0.2.
    """

    def __init__(self, sigma: float = 0.1) -> None:
        self.sigma = sigma

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(tensor) * self.sigma
        return torch.clamp(tensor + noise, 0.0, 1.0)

    def __repr__(self) -> str:
        return f"GaussianNoise(sigma={self.sigma})"


# ── Motion Blur ────────────────────────────────────────────────

class MotionBlur:
    """Approximate horizontal motion blur using a PIL box filter.

    Applied to PIL Image (before ToTensor).

    Args:
        kernel_size: Blur kernel size (odd integer). Higher = more blur.
    """

    def __init__(self, kernel_size: int = 11) -> None:
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.kernel_size = kernel_size

    def __call__(self, img: Image.Image) -> Image.Image:
        # Use PIL ImageFilter.BoxBlur as a simple horizontal motion approximation
        arr = np.array(img, dtype=np.float32)
        # Simple 1D horizontal kernel convolution per channel
        kernel = np.ones(self.kernel_size, dtype=np.float32) / self.kernel_size
        for c in range(arr.shape[2] if arr.ndim == 3 else 1):
            if arr.ndim == 3:
                arr[:, :, c] = np.apply_along_axis(
                    lambda row: np.convolve(row, kernel, mode="same"), axis=1, arr=arr[:, :, c]
                )
            else:
                arr = np.apply_along_axis(
                    lambda row: np.convolve(row, kernel, mode="same"), axis=1, arr=arr
                )
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def __repr__(self) -> str:
        return f"MotionBlur(kernel_size={self.kernel_size})"


# ── Brightness Shift ──────────────────────────────────────────

class BrightnessShift:
    """Add a constant brightness offset to a tensor in [0, 1].

    Applied AFTER ToTensor (expects float tensor in [0, 1]).

    Args:
        delta: Additive brightness offset (e.g. 0.2, 0.4, 0.6).
               Positive = brighter, Negative = darker.
    """

    def __init__(self, delta: float = 0.3) -> None:
        self.delta = delta

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.clamp(tensor + self.delta, 0.0, 1.0)

    def __repr__(self) -> str:
        return f"BrightnessShift(delta={self.delta})"


# ── Corrupted transform builder ────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_corrupted_transform(
    corruption_name: str,
    severity: float,
    image_size: int = 224,
) -> transforms.Compose:
    """Build a full evaluation transform with corruption injected.

    The corruption is sandwiched between ToTensor and Normalize so
    that it operates on raw [0, 1] pixel values (as required by
    the Gaussian noise and brightness shift formulas).

    For MotionBlur (PIL-based), it is applied before ToTensor.

    Args:
        corruption_name: One of 'gaussian_noise', 'motion_blur', 'brightness_shift'.
        severity:        Sigma / kernel_size / delta depending on corruption.
        image_size:      Final crop size. Default: 224.

    Returns:
        Full Compose transform suitable for val DataLoader.

    Raises:
        ValueError: If corruption_name is not recognised.
    """
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    base_pil = [
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
    ]

    if corruption_name == "motion_blur":
        kernel_size = int(severity)
        if kernel_size % 2 == 0:
            kernel_size += 1
        return transforms.Compose(
            base_pil + [MotionBlur(kernel_size=kernel_size), transforms.ToTensor(), normalize]
        )
    elif corruption_name == "gaussian_noise":
        sigma = float(severity)
        return transforms.Compose(
            base_pil + [transforms.ToTensor(), GaussianNoise(sigma=sigma), normalize]
        )
    elif corruption_name == "brightness_shift":
        delta = float(severity)
        return transforms.Compose(
            base_pil + [transforms.ToTensor(), BrightnessShift(delta=delta), normalize]
        )
    else:
        raise ValueError(
            f"Unknown corruption '{corruption_name}'. "
            "Choose from: gaussian_noise, motion_blur, brightness_shift."
        )
