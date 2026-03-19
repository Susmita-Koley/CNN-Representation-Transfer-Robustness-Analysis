"""
probing/layer_probe.py
─────────────────────────────────────────────────────────────
Layer-wise feature extraction and linear probing for Scenario 5.

Steps:
  1. Register forward hooks on named layers of the backbone.
  2. Extract features from those hook points for a given dataloader.
  3. Train a sklearn LogisticRegression on the extracted features.
  4. Report accuracy and feature norm statistics.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Hook-based multi-layer feature extractor.

    Registers forward hooks on named sub-modules and collects
    feature tensors during a forward pass.

    Args:
        model:       PyTorch model (backbone, not the wrapped version).
        layer_names: List of dot-separated module paths, e.g. ['layer1', 'layer4'].
    """

    def __init__(self, model: nn.Module, layer_names: List[str]) -> None:
        self.model = model
        self.layer_names = layer_names
        self._features: Dict[str, List[torch.Tensor]] = {n: [] for n in layer_names}
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward hooks on all requested layers."""
        for name in self.layer_names:
            try:
                module = dict(self.model.named_modules())[name]
            except KeyError:
                raise ValueError(
                    f"Layer '{name}' not found in model. "
                    f"Available: {list(dict(self.model.named_modules()).keys())[:20]}"
                )

            def make_hook(layer_name: str):
                def hook(module, input, output):
                    # Global average pool to a flat vector if spatial output
                    if isinstance(output, torch.Tensor):
                        feat = output.detach()
                        if feat.dim() == 4:
                            feat = feat.mean(dim=[2, 3])  # (B, C)
                        elif feat.dim() == 3:
                            feat = feat.mean(dim=1)  # e.g. (B, C)
                        self._features[layer_name].append(feat.cpu())
                return hook

            hook = module.register_forward_hook(make_hook(name))
            self._hooks.append(hook)

    def remove_hooks(self) -> None:
        """Remove all registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def extract(
        self,
        dataloader: DataLoader,
        device: torch.device,
        max_batches: Optional[int] = None,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Run dataloader through the model and collect features.

        Args:
            dataloader:  DataLoader to pass data through.
            device:      Computation device.
            max_batches: Optional limit on number of batches (for quick runs).

        Returns:
            Tuple of (features_dict, labels_array) where
            features_dict maps layer_name → numpy array (N, feat_dim).
        """
        self.model.eval()
        self.model.to(device)
        # Reset accumulator
        for name in self.layer_names:
            self._features[name] = []
        all_labels: List[int] = []

        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(
                tqdm(dataloader, desc="Extracting features", leave=False)
            ):
                if max_batches and batch_idx >= max_batches:
                    break
                inputs = inputs.to(device)
                self.model(inputs)  # triggers hooks
                all_labels.extend(targets.tolist())

        features_dict: Dict[str, np.ndarray] = {}
        for name in self.layer_names:
            if self._features[name]:
                features_dict[name] = torch.cat(self._features[name], dim=0).numpy()
            else:
                logger.warning("No features collected for layer '%s'.", name)

        labels_array = np.array(all_labels)
        self.remove_hooks()
        return features_dict, labels_array


def train_linear_probe(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    C: float = 1.0,
    max_iter: int = 1000,
    solver: str = "lbfgs",
) -> Dict[str, float]:
    """Train a logistic regression probe on extracted features.

    Args:
        train_features: (N_train, D) numpy array.
        train_labels:   (N_train,) numpy integer labels.
        val_features:   (N_val, D) numpy array.
        val_labels:     (N_val,) numpy integer labels.
        C:              Inverse regularisation strength.
        max_iter:       Max iterations for solver.
        solver:         sklearn LogisticRegression solver.

    Returns:
        Dict with 'train_acc' and 'val_acc' (0-100).
    """
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver=solver,
            multi_class="multinomial",
            n_jobs=-1,
        ),
    )
    pipe.fit(train_features, train_labels)
    train_acc = pipe.score(train_features, train_labels) * 100.0
    val_acc = pipe.score(val_features, val_labels) * 100.0
    logger.info("Linear probe — Train: %.2f%% | Val: %.2f%%", train_acc, val_acc)
    return {"train_acc": train_acc, "val_acc": val_acc, "pipeline": pipe}


def compute_feature_norms(features_dict: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Compute L2 norm statistics per layer.

    Args:
        features_dict: Dict mapping layer_name → array (N, D).

    Returns:
        Dict mapping layer_name → {'mean_norm', 'std_norm', 'median_norm'}.
    """
    stats: Dict[str, Dict[str, float]] = {}
    for name, feats in features_dict.items():
        norms = np.linalg.norm(feats, axis=1)
        stats[name] = {
            "mean_norm": float(norms.mean()),
            "std_norm": float(norms.std()),
            "median_norm": float(np.median(norms)),
        }
    return stats


def sample_pca_subset(
    dataloader: DataLoader,
    samples_per_class: int = 30,
    num_classes: int = 30,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Return indices of a balanced class subset for PCA visualisation.

    Samples `samples_per_class` examples per class, for a total of
    num_classes × samples_per_class samples.

    Args:
        dataloader:       DataLoader with (input, label) pairs.
        samples_per_class: Samples to collect per class.
        num_classes:      Total number of classes.
        seed:             Random seed.

    Returns:
        Tuple (selected_indices, selected_labels).
    """
    rng = np.random.default_rng(seed)
    class_indices: Dict[int, List[int]] = {c: [] for c in range(num_classes)}

    dataset = dataloader.dataset
    for idx in range(len(dataset)):  # type: ignore[arg-type]
        _, label = dataset[idx]  # type: ignore[index]
        if len(class_indices[label]) < samples_per_class:
            class_indices[label].append(idx)
        if all(len(v) >= samples_per_class for v in class_indices.values()):
            break

    selected_indices: List[int] = []
    selected_labels: List[int] = []
    for cls, idxs in class_indices.items():
        selected_indices.extend(idxs)
        selected_labels.extend([cls] * len(idxs))

    return selected_indices, selected_labels
