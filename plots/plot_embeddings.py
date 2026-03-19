"""
plots/plot_embeddings.py
─────────────────────────────────────────────────────────────
Feature embedding visualisation: PCA, t-SNE, UMAP.
All plots are class-coloured scatter plots.
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib as mpl
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

mpl.rcParams.update({"figure.dpi": 150})


def _scatter_2d(
    embedding: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    title: str,
    save_path: Optional[str],
    class_names: Optional[List[str]] = None,
) -> None:
    """Helper: scatter plot of 2D embedding coloured by class label."""
    cmap = cm.get_cmap("tab20", num_classes)
    fig, ax = plt.subplots(figsize=(9, 7))
    for cls in range(num_classes):
        mask = labels == cls
        label_str = class_names[cls] if class_names else str(cls)
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            color=cmap(cls),
            label=label_str,
            alpha=0.7,
            s=18,
        )
    ax.set_title(title)
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    if num_classes <= 20:
        ax.legend(loc="best", fontsize=6, ncol=2, markerscale=1.5)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    plt.close(fig)


def plot_pca(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    n_components: int = 2,
    title: str = "PCA",
    save_path: Optional[str] = None,
    class_names: Optional[List[str]] = None,
) -> np.ndarray:
    """PCA embedding and scatter plot.

    Args:
        features:    (N, D) feature matrix.
        labels:      (N,) integer class labels.
        num_classes: Total number of classes.
        n_components: PCA components to keep for initial reduction.
                      Final scatter always uses first 2 components.
        title:       Plot title.
        save_path:   Output path for the figure.
        class_names: Optional list of class name strings.

    Returns:
        2D PCA embedding array (N, 2).
    """
    pca = PCA(n_components=min(n_components, features.shape[1]))
    embedding = pca.fit_transform(features)
    explained = pca.explained_variance_ratio_[:2].sum() * 100
    full_title = f"{title}  (PC1+PC2 variance: {explained:.1f}%)"
    _scatter_2d(embedding[:, :2], labels, num_classes, full_title, save_path, class_names)
    return embedding[:, :2]


def plot_tsne(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    perplexity: float = 30,
    n_iter: int = 1000,
    title: str = "t-SNE",
    save_path: Optional[str] = None,
    class_names: Optional[List[str]] = None,
    pca_preprocess: int = 50,
) -> np.ndarray:
    """t-SNE embedding and scatter plot.

    Args:
        features:        (N, D) feature matrix.
        labels:          (N,) integer class labels.
        num_classes:     Total number of classes.
        perplexity:      t-SNE perplexity.
        n_iter:          Maximum iterations.
        title:           Plot title.
        save_path:       Output path for the figure.
        class_names:     Optional class name list.
        pca_preprocess:  Pre-reduce to this many dimensions with PCA before t-SNE.

    Returns:
        2D t-SNE embedding array (N, 2).
    """
    # Optional PCA pre-processing for speed
    if pca_preprocess and features.shape[1] > pca_preprocess:
        features = PCA(n_components=min(pca_preprocess, features.shape[1])).fit_transform(features)

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=n_iter,
        random_state=42,
        init="pca",
    )
    embedding = tsne.fit_transform(features)
    _scatter_2d(embedding, labels, num_classes, title, save_path, class_names)
    return embedding


def plot_umap(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    title: str = "UMAP",
    save_path: Optional[str] = None,
    class_names: Optional[List[str]] = None,
) -> Optional[np.ndarray]:
    """UMAP embedding and scatter plot.

    Falls back gracefully if umap-learn is not installed.

    Args:
        features:    (N, D) feature matrix.
        labels:      (N,) integer class labels.
        num_classes: Total number of classes.
        n_neighbors: UMAP n_neighbors parameter.
        min_dist:    UMAP min_dist parameter.
        title:       Plot title.
        save_path:   Output path for the figure.
        class_names: Optional class name list.

    Returns:
        2D UMAP embedding or None if umap-learn unavailable.
    """
    try:
        import umap  # type: ignore
    except ImportError:
        import logging
        logging.getLogger(__name__).warning(
            "umap-learn not installed. Skipping UMAP plot. Install with: pip install umap-learn"
        )
        return None

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=42,
    )
    embedding = reducer.fit_transform(features)
    _scatter_2d(embedding, labels, num_classes, title, save_path, class_names)
    return embedding
