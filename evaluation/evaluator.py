"""
evaluation/evaluator.py
─────────────────────────────────────────────────────────────
Model evaluation utilities.
Computes accuracy, per-class metrics, and confusion matrix
on any DataLoader (clean or corrupted).
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.metrics import topk_accuracy, compute_confusion_matrix

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluates a model on a DataLoader and collects metrics.

    Args:
        model:       PyTorch model in eval mode.
        device:      Computation device.
        num_classes: Number of target classes.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        num_classes: int = 30,
    ) -> None:
        self.model = model
        self.device = device
        self.num_classes = num_classes

    def evaluate(
        self,
        dataloader: DataLoader,
        desc: str = "Evaluating",
    ) -> Dict[str, object]:
        """Run evaluation and return metrics.

        Args:
            dataloader: DataLoader to evaluate on.
            desc:       TQDM description string.

        Returns:
            Dict with 'top1_acc', 'top5_acc', 'confusion_matrix',
            'all_preds', 'all_targets'.
        """
        self.model.eval()
        self.model.to(self.device)

        all_outputs: List[torch.Tensor] = []
        all_preds: List[int] = []
        all_targets: List[int] = []

        with torch.no_grad():
            for inputs, targets in tqdm(dataloader, desc=desc, leave=False):
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                outputs = self.model(inputs)

                preds = outputs.argmax(dim=1)
                all_preds.extend(preds.cpu().tolist())
                all_targets.extend(targets.cpu().tolist())
                all_outputs.append(outputs.cpu())

        all_outputs_t = torch.cat(all_outputs, dim=0)
        all_targets_t = torch.tensor(all_targets)

        accs = topk_accuracy(all_outputs_t, all_targets_t, topk=(1, 5))
        top1_acc = accs[0]
        top5_acc = accs[1] if all_outputs_t.shape[1] >= 5 else accs[0]

        cm = compute_confusion_matrix(all_preds, all_targets, self.num_classes)

        logger.info("%s — Top-1: %.2f%% | Top-5: %.2f%%", desc, top1_acc, top5_acc)

        return {
            "top1_acc": top1_acc,
            "top5_acc": top5_acc,
            "confusion_matrix": cm,
            "all_preds": all_preds,
            "all_targets": all_targets,
        }
