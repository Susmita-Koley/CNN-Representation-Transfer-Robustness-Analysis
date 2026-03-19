"""
report/export_tables.py
─────────────────────────────────────────────────────────────
Export experiment results to CSV and LaTeX tables.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def records_to_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert list of record dicts to a pandas DataFrame.

    Args:
        records: List of flat dicts (one per model/scenario/metric).

    Returns:
        pd.DataFrame.
    """
    return pd.DataFrame(records)


def export_csv(df: pd.DataFrame, path: str) -> None:
    """Save DataFrame to CSV.

    Args:
        df:   DataFrame to export.
        path: Destination file path.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def export_latex(
    df: pd.DataFrame,
    path: str,
    caption: str = "Results",
    label: str = "tab:results",
    float_fmt: str = "%.2f",
) -> None:
    """Export DataFrame as a LaTeX tabular environment.

    Args:
        df:        DataFrame to export.
        path:      Destination .tex file path.
        caption:   Table caption.
        label:     LaTeX label.
        float_fmt: Format string for float values.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    latex_str = df.to_latex(
        index=False,
        caption=caption,
        label=label,
        float_format=float_fmt,
        escape=True,
    )
    with open(path, "w") as f:
        f.write(latex_str)


def build_efficiency_table(efficiency_records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Build the standard model efficiency table.

    Args:
        efficiency_records: List of dicts with keys:
            model, params_M, macs_G, flops_G

    Returns:
        DataFrame with columns: Model | Params (M) | MACs (G) | FLOPs (G)
    """
    rows = []
    for r in efficiency_records:
        rows.append({
            "Model": r.get("model", ""),
            "Params (M)": round(r.get("params", 0) / 1e6, 2),
            "MACs (G)": round(r.get("macs", 0) / 1e9, 2),
            "FLOPs (G)": round(r.get("flops", 0) / 1e9, 2),
        })
    return pd.DataFrame(rows)


def build_results_table(results_records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Build the standard results table.

    Args:
        results_records: List of dicts with at minimum:
            model, scenario, val_acc, params

    Returns:
        DataFrame with columns: Model | Scenario | Val Acc (%) | Params (M)
    """
    rows = []
    for r in results_records:
        rows.append({
            "Model": r.get("model", ""),
            "Scenario": r.get("scenario", ""),
            "Val Acc (%)": round(r.get("val_acc", 0.0), 2),
            "Params (M)": round(r.get("params", 0) / 1e6, 2),
            "Train Time (s)": round(r.get("train_time_s", 0), 1),
        })
    return pd.DataFrame(rows)
