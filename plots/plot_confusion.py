"""
plots/plot_confusion.py
─────────────────────────────────────────────────────────────
Confusion matrix visualisation using seaborn.
"""

from pathlib import Path
from typing import List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

mpl.rcParams.update({"figure.dpi": 150})


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    normalize: bool = True,
    save_path: Optional[str] = None,
) -> None:
    """Plot a confusion matrix as a seaborn heatmap.

    Args:
        cm:           Confusion matrix (num_classes × num_classes).
        class_names:  Optional list of class label strings.
        title:        Figure title.
        normalize:    If True, normalise rows to [0, 1] per prediction.
        save_path:    Optional file path to save the figure.
    """
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_plot = cm.astype(float) / row_sums
        fmt = ".2f"
        vmin, vmax = 0.0, 1.0
    else:
        cm_plot = cm
        fmt = "d"
        vmin, vmax = None, None

    n = cm.shape[0]
    fig_size = max(8, n // 3)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    # Skip per-cell annotation if too many classes (clutters plot)
    annot = n <= 20
    sns.heatmap(
        cm_plot,
        ax=ax,
        cmap="Blues",
        annot=annot,
        fmt=fmt if annot else "",
        xticklabels=class_names if class_names else "auto",
        yticklabels=class_names if class_names else "auto",
        vmin=vmin,
        vmax=vmax,
        linewidths=0.3 if annot else 0,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    if class_names and n > 10:
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)

    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)
