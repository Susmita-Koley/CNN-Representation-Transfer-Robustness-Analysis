"""
plots/plot_curves.py
─────────────────────────────────────────────────────────────
Plot training/validation accuracy and loss curves.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

sns.set_theme(style="darkgrid", palette="muted")
mpl.rcParams.update({"figure.dpi": 150, "font.size": 11})

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def plot_accuracy_curves(
    train_accs: List[float],
    val_accs: List[float],
    title: str = "Accuracy Curves",
    save_path: Optional[str] = None,
) -> None:
    """Plot train and validation accuracy over epochs.

    Args:
        train_accs: Per-epoch training accuracy (%).
        val_accs:   Per-epoch validation accuracy (%).
        title:      Figure title.
        save_path:  If given, saves the figure to this path.
    """
    epochs = list(range(1, len(train_accs) + 1))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_accs, label="Train", color=COLORS[0], linewidth=2)
    ax.plot(epochs, val_accs, label="Val", color=COLORS[1], linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title)
    ax.legend()
    ax.set_ylim(0, 100)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)


def plot_loss_curves(
    train_losses: List[float],
    title: str = "Training Loss",
    save_path: Optional[str] = None,
) -> None:
    """Plot training loss over epochs.

    Args:
        train_losses: Per-epoch training loss values.
        title:        Figure title.
        save_path:    Optional save path.
    """
    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, color=COLORS[2], linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)


def plot_multi_accuracy_curves(
    histories: Dict[str, List[float]],
    metric: str = "val_acc",
    title: str = "Validation Accuracy Comparison",
    xlabel: str = "Epoch",
    save_path: Optional[str] = None,
) -> None:
    """Plot multiple accuracy series on the same axes.

    Args:
        histories:  Dict mapping label → list of per-epoch values.
        metric:     Label for the Y-axis.
        title:      Figure title.
        xlabel:     X-axis label.
        save_path:  Optional save path.
    """
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, (label, values) in enumerate(histories.items()):
        epochs = list(range(1, len(values) + 1))
        ax.plot(epochs, values, label=label, color=COLORS[i % len(COLORS)], linewidth=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)


def plot_accuracy_vs_x(
    x_values: List[float],
    y_values: List[float],
    x_label: str,
    y_label: str = "Validation Accuracy (%)",
    title: str = "",
    model_name: str = "",
    save_path: Optional[str] = None,
) -> None:
    """Generic scatter + line plot for Accuracy vs. some X variable.

    E.g. Accuracy vs dataset size, or vs unfrozen parameter%.

    Args:
        x_values:   X-axis values.
        y_values:   Corresponding accuracy values.
        x_label:    X-axis label string.
        y_label:    Y-axis label string.
        title:      Figure title.
        model_name: If given, added to title.
        save_path:  Optional save path.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x_values, y_values, "o-", color=COLORS[0], linewidth=2, markersize=8)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    full_title = title if not model_name else f"{title} — {model_name}"
    ax.set_title(full_title)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)
