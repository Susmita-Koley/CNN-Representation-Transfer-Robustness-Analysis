"""
plots/plot_gradients.py
─────────────────────────────────────────────────────────────
Gradient norm heatmap across layers and epochs (Scenario 2).
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

mpl.rcParams.update({"figure.dpi": 150})


def _shorten_name(name: str, max_len: int = 40) -> str:
    """Shorten long parameter names for readability."""
    parts = name.split(".")
    if len(name) > max_len and len(parts) > 3:
        return ".".join(parts[:2]) + "…" + parts[-1]
    return name


def plot_gradient_heatmap(
    grad_norms: Dict[str, List[float]],
    title: str = "Gradient Norm Heatmap",
    top_n_layers: int = 30,
    save_path: Optional[str] = None,
) -> None:
    """Heatmap of per-layer gradient norms across training steps.

    Args:
        grad_norms:   Dict mapping param_name → list of per-step norm values.
        title:        Figure title.
        top_n_layers: Show only the top-N layers (by mean gradient norm).
        save_path:    Optional save path.
    """
    if not grad_norms:
        return

    # Trim to layers with non-zero gradients
    filtered = {k: v for k, v in grad_norms.items() if any(x > 0 for x in v)}
    if not filtered:
        return

    # Select top_n_layers by mean gradient magnitude
    mean_norms = {k: np.mean(v) for k, v in filtered.items()}
    top_keys = sorted(mean_norms, key=mean_norms.get, reverse=True)[:top_n_layers]

    # Build matrix (layers × steps)
    max_len = max(len(filtered[k]) for k in top_keys)
    matrix = np.zeros((len(top_keys), max_len))
    for row_idx, key in enumerate(top_keys):
        vals = filtered[key]
        matrix[row_idx, : len(vals)] = vals

    short_names = [_shorten_name(k) for k in top_keys]

    fig_h = max(6, len(top_keys) // 3)
    fig, ax = plt.subplots(figsize=(12, fig_h))
    sns.heatmap(
        matrix,
        ax=ax,
        cmap="viridis",
        yticklabels=short_names,
        xticklabels=False,
        cbar_kws={"label": "Gradient Norm"},
    )
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Layer")
    ax.set_title(title)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)


def plot_gradient_norm_bars(
    grad_norms: Dict[str, List[float]],
    title: str = "Mean Gradient Norms per Layer",
    top_n_layers: int = 20,
    save_path: Optional[str] = None,
) -> None:
    """Horizontal bar chart: mean gradient norm per layer.

    Args:
        grad_norms:   Dict mapping param_name → list of per-step norm values.
        title:        Figure title.
        top_n_layers: Number of layers to show.
        save_path:    Optional save path.
    """
    if not grad_norms:
        return

    mean_norms = {_shorten_name(k): np.mean(v) for k, v in grad_norms.items() if v}
    sorted_layers = sorted(mean_norms.items(), key=lambda x: x[1], reverse=True)[:top_n_layers]

    names, values = zip(*sorted_layers) if sorted_layers else ([], [])

    fig, ax = plt.subplots(figsize=(9, max(4, len(names) // 3)))
    ax.barh(list(reversed(names)), list(reversed(values)), color="#4C72B0")
    ax.set_xlabel("Mean Gradient Norm")
    ax.set_title(title)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)
