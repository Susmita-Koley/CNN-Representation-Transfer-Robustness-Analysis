"""
utils/metrics.py
─────────────────────────────────────────────────────────────
Metric computation utilities.
- Accuracy (top-1, top-5)
- Confusion matrix
- Corruption Error (CE)
- Relative Robustness (RR)
"""

from typing import List, Tuple, Optional
import numpy as np
import torch
from sklearn.metrics import confusion_matrix


def topk_accuracy(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    topk: Tuple[int, ...] = (1,),
) -> List[float]:
    """Compute top-k accuracy from logit outputs.

    Args:
        outputs: Logit tensor of shape (N, C).
        targets: Ground-truth label tensor of shape (N,).
        topk:    Tuple of k values to compute accuracy for.

    Returns:
        List of float accuracies (0-100) corresponding to each k.
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = targets.size(0)
        _, pred = outputs.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        results = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            results.append((correct_k * 100.0 / batch_size).item())
        return results


def compute_confusion_matrix(
    all_preds: List[int],
    all_targets: List[int],
    num_classes: int,
) -> np.ndarray:
    """Compute confusion matrix.

    Args:
        all_preds:   List of predicted class indices.
        all_targets: List of true class indices.
        num_classes: Total number of classes.

    Returns:
        Confusion matrix of shape (num_classes, num_classes).
    """
    labels = list(range(num_classes))
    return confusion_matrix(all_targets, all_preds, labels=labels)


def corruption_error(acc_corrupted: float) -> float:
    """Corruption Error (CE = 1 - accuracy on corrupted data).

    Args:
        acc_corrupted: Accuracy on corrupted data (0-100).

    Returns:
        Corruption error in [0, 1].
    """
    return 1.0 - (acc_corrupted / 100.0)


def relative_robustness(acc_corrupted: float, acc_clean: float) -> float:
    """Relative Robustness (RR = acc_corrupted / acc_clean).

    Args:
        acc_corrupted: Accuracy on corrupted data (0-100).
        acc_clean:     Accuracy on clean data (0-100).

    Returns:
        RR in [0, 1].
    """
    if acc_clean == 0:
        return 0.0
    return acc_corrupted / acc_clean


def performance_drop(acc_full: float, acc_few: float) -> float:
    """Relative performance drop Δ = (Acc_full - Acc_few) / Acc_full.

    Args:
        acc_full: Accuracy with 100% data.
        acc_few:  Accuracy with reduced data.

    Returns:
        Δ in [0, 1].
    """
    if acc_full == 0:
        return 0.0
    return (acc_full - acc_few) / acc_full
