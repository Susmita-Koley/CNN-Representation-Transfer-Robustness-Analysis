"""
experiments/trainer.py
─────────────────────────────────────────────────────────────
Generic Trainer class for all 5 experimental scenarios.

Features:
  - Training loop with tqdm progress bars
  - Automatic Mixed Precision (AMP) via torch.cuda.amp
  - Early stopping (patience-based)
  - Cosine / Step LR scheduler
  - Per-epoch gradient norm logging (optional)
  - Checkpoint saving to per-scenario/per-model dirs
  - TensorBoard + JSON-line logging
  - VRAM usage logging
"""

import os
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.metrics import topk_accuracy, compute_confusion_matrix
from utils.logging_utils import TensorBoardLogger, JSONLogger
from utils.gpu_utils import get_vram_usage

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Patience-based early stopping.

    Args:
        patience: Epochs without improvement before stopping.
        delta:    Minimum required improvement.
    """

    def __init__(self, patience: int = 7, delta: float = 1e-4) -> None:
        self.patience = patience
        self.delta = delta
        self.best_score: Optional[float] = None
        self.counter = 0
        self.stop = False

    def __call__(self, val_metric: float) -> bool:
        """Returns True if training should stop."""
        if self.best_score is None or val_metric > self.best_score + self.delta:
            self.best_score = val_metric
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return self.stop


def _build_optimizer(
    model: nn.Module, name: str = "adam", lr: float = 1e-3, weight_decay: float = 1e-4
) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if name.lower() == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    elif name.lower() == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {name}")


def _build_scheduler(
    optimizer: torch.optim.Optimizer, name: str = "cosine", epochs: int = 30
) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    elif name == "none":
        return None
    raise ValueError(f"Unknown scheduler: {name}")


class Trainer:
    """Generic training driver shared across all experimental scenarios.

    Supports AMP (mixed precision) for reduced VRAM usage on CUDA.

    Args:
        model:              PyTorch model.
        train_loader:       Training DataLoader.
        val_loader:         Validation DataLoader.
        device:             Compute device.
        epochs:             Maximum training epochs.
        lr:                 Base learning rate.
        weight_decay:       L2 regularisation.
        optimizer_name:     'adam' or 'sgd'.
        scheduler_name:     'cosine', 'step', or 'none'.
        early_stopping_patience: Epochs to wait before stopping.
        checkpoint_dir:     Directory to save .pth checkpoints.
        experiment_name:    Used to name checkpoint and log files.
        log_dir:            Directory for TensorBoard and JSON logs.
        use_tensorboard:    Enable TensorBoard logging.
        log_gradient_norms: Whether to track per-layer gradient norms.
        num_classes:        Number of target classes.
        use_amp:            Enable Automatic Mixed Precision (CUDA only).
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        epochs: int = 30,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        optimizer_name: str = "adam",
        scheduler_name: str = "cosine",
        early_stopping_patience: int = 7,
        checkpoint_dir: str = "results/checkpoints",
        experiment_name: str = "experiment",
        log_dir: str = "results/logs",
        use_tensorboard: bool = True,
        log_gradient_norms: bool = True,
        num_classes: int = 30,
        use_amp: bool = True,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = epochs
        self.experiment_name = experiment_name
        self.checkpoint_dir = checkpoint_dir
        self.log_gradient_norms = log_gradient_norms
        self.num_classes = num_classes

        # AMP only makes sense on CUDA
        self.use_amp = use_amp and (device.type == "cuda")
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = _build_optimizer(model, optimizer_name, lr, weight_decay)
        self.scheduler = _build_scheduler(self.optimizer, scheduler_name, epochs)
        self.early_stopping = EarlyStopping(patience=early_stopping_patience)

        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        self.tb_logger = TensorBoardLogger(
            log_dir=os.path.join(log_dir, "tensorboard"),
            enabled=use_tensorboard,
        )
        self.json_logger = JSONLogger(
            os.path.join(log_dir, f"{experiment_name}_metrics.jsonl")
        )

        self.train_losses: List[float] = []
        self.train_accs: List[float] = []
        self.val_accs: List[float] = []
        self.grad_norms: Dict[str, List[float]] = {}
        self.best_val_acc: float = 0.0
        self.best_epoch: int = 0
        self.total_train_time: float = 0.0

        logger.info(
            "Trainer: %s | device=%s | AMP=%s | epochs=%d | optimizer=%s | scheduler=%s",
            experiment_name, device, self.use_amp, epochs, optimizer_name, scheduler_name,
        )

    # ── Training ───────────────────────────────────────────────

    def _train_epoch(self, epoch: int) -> Tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"  [Epoch {epoch:03d}/{self.epochs}] Train",
            leave=False,
            unit="batch",
        )
        for inputs, targets in pbar:
            inputs, targets = inputs.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', enabled=self.use_amp):
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

            self.scaler.scale(loss).backward()

            if self.log_gradient_norms:
                # Unscale before reading gradients
                self.scaler.unscale_(self.optimizer)
                self._collect_grad_norms()

            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=1)
            correct += preds.eq(targets).sum().item()
            total += inputs.size(0)

            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{100.*correct/total:.1f}%",
            )

        return total_loss / total, 100.0 * correct / total

    def _eval_epoch(self) -> Tuple[float, List[int], List[int]]:
        self.model.eval()
        correct = 0
        total = 0
        all_preds: List[int] = []
        all_targets: List[int] = []

        with torch.no_grad():
            for inputs, targets in tqdm(self.val_loader, desc="  [Val]", leave=False, unit="batch"):
                inputs, targets = inputs.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    outputs = self.model(inputs)
                preds = outputs.argmax(dim=1)
                correct += preds.eq(targets).sum().item()
                total += inputs.size(0)
                all_preds.extend(preds.cpu().tolist())
                all_targets.extend(targets.cpu().tolist())

        return 100.0 * correct / total, all_preds, all_targets

    def _collect_grad_norms(self) -> None:
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                norm = param.grad.norm(2).item()
                self.grad_norms.setdefault(name, []).append(norm)

    def _save_checkpoint(self, epoch: int, val_acc: float, is_best: bool = False) -> None:
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_acc": val_acc,
            "experiment_name": self.experiment_name,
        }
        if self.scheduler:
            state["scheduler_state_dict"] = self.scheduler.state_dict()

        latest = os.path.join(self.checkpoint_dir, f"{self.experiment_name}_latest.pth")
        torch.save(state, latest)
        if is_best:
            best = os.path.join(self.checkpoint_dir, f"{self.experiment_name}_best.pth")
            torch.save(state, best)
            logger.info("    ✓ Best checkpoint saved (val_acc=%.2f%%)", val_acc)

    def load_best_checkpoint(self) -> bool:
        best = os.path.join(self.checkpoint_dir, f"{self.experiment_name}_best.pth")
        if not os.path.exists(best):
            logger.warning("No checkpoint at %s", best)
            return False
        state = torch.load(best, map_location=self.device)
        self.model.load_state_dict(state["model_state_dict"])
        logger.info("Loaded checkpoint: epoch=%d, val_acc=%.2f%%", state["epoch"], state["val_acc"])
        return True

    # ── Main fit ───────────────────────────────────────────────

    def fit(self) -> Dict[str, object]:
        """Run the full training loop. Returns history dict."""
        logger.info(
            "══════════════════════════════════════════════════════════════\n"
            "  Experiment : %s\n"
            "  Device     : %s  |  AMP: %s\n"
            "  Epochs     : %d  |  Trainable params: %dM\n"
            "══════════════════════════════════════════════════════════════",
            self.experiment_name,
            self.device,
            "ON" if self.use_amp else "OFF",
            self.epochs,
            sum(p.numel() for p in self.model.parameters() if p.requires_grad) // 1_000_000,
        )

        t_start = time.time()

        for epoch in range(1, self.epochs + 1):
            t_epoch = time.time()

            train_loss, train_acc = self._train_epoch(epoch)
            val_acc, val_preds, val_targets = self._eval_epoch()

            if self.scheduler:
                self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]
            epoch_time = time.time() - t_epoch

            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)

            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_epoch = epoch

            self._save_checkpoint(epoch, val_acc, is_best)

            # VRAM report
            vram_used, vram_total = get_vram_usage(self.device)
            vram_str = f"{vram_used:.0f}/{vram_total:.0f} MB" if vram_total > 0 else "N/A"

            logger.info(
                "  Epoch %03d/%03d | Loss: %.4f | TrainAcc: %6.2f%% | ValAcc: %6.2f%% "
                "| LR: %.2e | VRAM: %s | %.1fs%s",
                epoch, self.epochs, train_loss, train_acc, val_acc,
                current_lr, vram_str, epoch_time,
                " ★ Best" if is_best else "",
            )

            record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 3),
                "val_acc": round(val_acc, 3),
                "lr": current_lr,
                "vram_used_mb": round(vram_used, 1),
                "epoch_time_s": round(epoch_time, 1),
            }
            self.json_logger.log(record)
            self.tb_logger.add_scalars("Loss", {"train": train_loss}, epoch)
            self.tb_logger.add_scalars("Accuracy", {"train": train_acc, "val": val_acc}, epoch)
            self.tb_logger.add_scalar("LR", current_lr, epoch)
            self.tb_logger.add_scalar("VRAM_MB", vram_used, epoch)

            if self.early_stopping(val_acc):
                logger.info("  Early stopping at epoch %d.", epoch)
                break

        self.total_train_time = time.time() - t_start
        self.tb_logger.close()

        logger.info(
            "  Training finished ─ Best ValAcc: %.2f%% @ epoch %d | Total: %.1fs",
            self.best_val_acc, self.best_epoch, self.total_train_time,
        )

        return {
            "train_losses": self.train_losses,
            "train_accs":   self.train_accs,
            "val_accs":     self.val_accs,
            "best_val_acc": self.best_val_acc,
            "best_epoch":   self.best_epoch,
            "total_train_time_s": self.total_train_time,
            "grad_norms":   self.grad_norms,
        }
