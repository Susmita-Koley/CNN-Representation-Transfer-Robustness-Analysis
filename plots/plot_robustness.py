"""
plots/plot_robustness.py
─────────────────────────────────────────────────────────────
Corruption robustness visualisation for Scenario 4.
Plots accuracy vs corruption severity for multiple corruption types.
"""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

sns.set_theme(style="darkgrid")
mpl.rcParams.update({"figure.dpi": 150})

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
MARKERS = ["o", "s", "^", "D", "v"]


def plot_robustness_curves(
    results: Dict[str, Dict[str, List[float]]],
    model_name: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot accuracy vs severity for each corruption type.

    Args:
        results:    Dict: corruption_name → {'severities': [...], 'accuracies': [...]}
        model_name: Model label for the title.
        save_path:  Optional save path.
    """
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, (corruption, data) in enumerate(results.items()):
        ax.plot(
            data["severities"],
            data["accuracies"],
            label=corruption.replace("_", " ").title(),
            color=COLORS[i % len(COLORS)],
            marker=MARKERS[i % len(MARKERS)],
            linewidth=2,
            markersize=8,
        )

    ax.set_xlabel("Severity")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title(f"Corruption Robustness — {model_name}")
    ax.legend()
    ax.set_ylim(0, 100)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)


def plot_corruption_bar(
    model_names: List[str],
    corruption_errors: List[float],
    corruption_name: str = "Corruption",
    severity_label: str = "",
    save_path: Optional[str] = None,
) -> None:
    """Bar chart: Corruption Error (CE) per model.

    Args:
        model_names:        List of model name strings.
        corruption_errors:  Corresponding CE values.
        corruption_name:    Corruption type label.
        severity_label:     Severity description for title.
        save_path:          Optional save path.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(model_names, corruption_errors, color=COLORS, edgecolor="white")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylabel("Corruption Error (CE = 1 - Acc)")
    ax.set_title(f"Corruption Error: {corruption_name} {severity_label}")
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)
