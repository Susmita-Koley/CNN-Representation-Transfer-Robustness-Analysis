"""
plots/plot_layerwise.py
─────────────────────────────────────────────────────────────
Layer-wise feature probing visualisation (Scenario 5).
"""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import seaborn as sns

sns.set_theme(style="darkgrid")
mpl.rcParams.update({"figure.dpi": 150})

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def plot_layerwise_accuracy(
    layer_names: List[str],
    accuracies: List[float],
    model_name: str = "",
    save_path: Optional[str] = None,
) -> None:
    """Line + marker plot: linear probe accuracy vs layer depth.

    Args:
        layer_names:  Ordered list of layer names (early → deep).
        accuracies:   Corresponding probe accuracies (%).
        model_name:   For the title.
        save_path:    Optional save path.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        layer_names,
        accuracies,
        "o-",
        color=COLORS[0],
        linewidth=2,
        markersize=10,
    )
    for i, (name, acc) in enumerate(zip(layer_names, accuracies)):
        ax.annotate(f"{acc:.1f}%", (name, acc), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=10)
    ax.set_xlabel("Layer (Shallow → Deep)")
    ax.set_ylabel("Probe Accuracy (%)")
    ax.set_title(f"Layer-Wise Probe Accuracy — {model_name}")
    ax.set_ylim(0, 100)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)


def plot_layerwise_multi_model(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
) -> None:
    """Multi-model comparison of layer-wise probe accuracy.

    Args:
        results:   Dict: model_name → {layer_name: accuracy}
        save_path: Optional save path.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (model_name, layer_accs) in enumerate(results.items()):
        layers = list(layer_accs.keys())
        accs = list(layer_accs.values())
        ax.plot(
            layers, accs,
            "o-",
            label=model_name,
            color=COLORS[i % len(COLORS)],
            linewidth=2,
            markersize=9,
        )
    ax.set_xlabel("Layer Depth")
    ax.set_ylabel("Probe Accuracy (%)")
    ax.set_title("Layer-Wise Probing — All Models")
    ax.legend()
    ax.set_ylim(0, 100)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)


def plot_feature_norms(
    layer_names: List[str],
    mean_norms: List[float],
    std_norms: List[float],
    model_name: str = "",
    save_path: Optional[str] = None,
) -> None:
    """Bar chart of feature L2 norm statistics per layer.

    Args:
        layer_names: Layer names.
        mean_norms:  Mean L2 norms per layer.
        std_norms:   Std dev of L2 norms per layer.
        model_name:  For the title.
        save_path:   Optional save path.
    """
    x = np.arange(len(layer_names))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x, mean_norms, yerr=std_norms, color=COLORS[:len(layer_names)],
           edgecolor="white", capsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(layer_names)
    ax.set_ylabel("Mean Feature L2 Norm")
    ax.set_title(f"Feature Norms Across Layers — {model_name}")
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)
