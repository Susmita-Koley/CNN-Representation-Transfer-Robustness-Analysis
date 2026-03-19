"""
datasets/aid_dataset.py
─────────────────────────────────────────────────────────────
AID (Aerial Images Dataset) data loading utilities.

Dataset structure expected:
    AID/
        Airport/
            img_001.jpg
        ...
        Wetland/
            img_xyz.jpg

Uses torchvision.datasets.ImageFolder with configurable train/val
split and standard ImageNet normalisation.
"""

import os
from pathlib import Path
from typing import Tuple, Optional, List

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
import numpy as np


# ── ImageNet statistics ───────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(
    image_size: int = 224,
    is_training: bool = True,
) -> transforms.Compose:
    """Build train or validation transform pipeline.

    Train pipeline:
        Resize → RandomResizedCrop → RandomHorizontalFlip → ToTensor → Normalize

    Val pipeline:
        Resize(256) → CenterCrop(224) → ToTensor → Normalize

    Args:
        image_size: Target crop/resize size. Default: 224.
        is_training: If True, return augmented training transforms.

    Returns:
        torchvision.transforms.Compose instance.
    """
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if is_training:
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.RandomResizedCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                transforms.ToTensor(),
                normalize,
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalize,
            ]
        )


def split_dataset(
    dataset: datasets.ImageFolder,
    train_fraction: float = 0.8,
    seed: int = 42,
) -> Tuple[Subset, Subset]:
    """Stratified (per-class) random split into train and validation subsets.

    Args:
        dataset:        Full ImageFolder dataset (no transforms applied yet).
        train_fraction: Fraction of data for training. Default: 0.8.
        seed:           Random seed for reproducibility.

    Returns:
        Tuple of (train_subset, val_subset).
    """
    rng = np.random.default_rng(seed)
    targets = np.array(dataset.targets)
    classes = np.unique(targets)

    train_indices: List[int] = []
    val_indices: List[int] = []

    for cls in classes:
        cls_indices = np.where(targets == cls)[0]
        rng.shuffle(cls_indices)
        n_train = int(len(cls_indices) * train_fraction)
        train_indices.extend(cls_indices[:n_train].tolist())
        val_indices.extend(cls_indices[n_train:].tolist())

    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def get_subset_by_fraction(
    subset: Subset,
    fraction: float = 1.0,
    seed: int = 42,
) -> Subset:
    """Sample a random fraction of a Subset (for few-shot scenarios).

    Args:
        subset:   Existing Subset (wraps an ImageFolder).
        fraction: Fraction of indices to keep. E.g. 0.05 = 5%.
        seed:     Random seed.

    Returns:
        Smaller Subset with ~fraction of the original indices.
    """
    if fraction >= 1.0:
        return subset

    indices = list(subset.indices)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    n_keep = max(1, int(len(indices) * fraction))
    return Subset(subset.dataset, indices[:n_keep])


class TransformSubset(Dataset):
    """Wraps a Subset and applies a transform to each sample.

    This is necessary because Subset doesn't carry its own transform,
    so train and val splits can have different augmentations.

    Args:
        subset:    A torch.utils.data.Subset wrapping an ImageFolder.
        transform: Transform to apply to PIL images.
    """

    def __init__(self, subset: Subset, transform: transforms.Compose) -> None:
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        # Subset.__getitem__ calls dataset.__getitem__ with the mapped index,
        # which applies dataset.transform — but we override it here.
        original_transform = self.subset.dataset.transform  # type: ignore[attr-defined]
        self.subset.dataset.transform = self.transform  # type: ignore[attr-defined]
        sample, label = self.subset[idx]
        self.subset.dataset.transform = original_transform  # type: ignore[attr-defined]
        return sample, label

    @property
    def targets(self) -> List[int]:
        """Expose targets list for compatibility."""
        return [self.subset.dataset.targets[i] for i in self.subset.indices]  # type: ignore[attr-defined]


def build_dataloaders(
    root: str,
    train_fraction: float = 0.8,
    seed: int = 42,
    image_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 4,
    pin_memory: bool = True,
    subset_fraction: float = 1.0,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Build train and validation DataLoaders for the AID dataset.

    Args:
        root:             Root directory containing class subdirectoryes.
        train_fraction:   Train/val split ratio.
        seed:             Global reproducibility seed.
        image_size:       Crop size (default 224).
        batch_size:       Mini-batch size.
        num_workers:      DataLoader worker processes.
        pin_memory:       Pin memory for faster GPU transfer.
        subset_fraction:  Fraction of training data to use (for few-shot).

    Returns:
        Tuple of (train_loader, val_loader, class_names).
    """
    # Load full dataset without any transform (we apply separately)
    full_dataset = datasets.ImageFolder(root=root, transform=None)
    class_names: List[str] = full_dataset.classes

    train_subset, val_subset = split_dataset(full_dataset, train_fraction, seed)

    # Apply few-shot subsampling to training only
    if subset_fraction < 1.0:
        train_subset = get_subset_by_fraction(train_subset, subset_fraction, seed)

    train_transforms = get_transforms(image_size, is_training=True)
    val_transforms = get_transforms(image_size, is_training=False)

    train_dataset = TransformSubset(train_subset, train_transforms)
    val_dataset = TransformSubset(val_subset, val_transforms)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )
    return train_loader, val_loader, class_names
