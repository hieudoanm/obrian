"""Embedding figures — PCA scatter for 2-D array outputs.

Model outputs that are matrices (n_samples × dim, dim ≥ 3) get a
deterministic PCA projection scatter; dim == 2 gets a plain scatter.
Everything is numpy-only — no sklearn dependency.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from obrian_desktop.core.viz.util import fig_b64, mpl

_MAX_POINTS = 20_000
_MIN_SAMPLES = 8


def embedding_figures(arrays: dict[str, Any], max_figures: int = 3) -> list[dict[str, str]]:
    """``[{title, png_b64}]`` PCA/scatter figures for eligible arrays."""
    out: list[dict[str, str]] = []
    for name, arr in arrays.items():
        if len(out) >= max_figures:
            break
        try:
            png = _embedding_fig(np.asarray(arr), str(name))
        except Exception:
            continue
        if png:
            out.append({"title": f"Embedding · {name}", "png_b64": png})
    return out


def _embedding_fig(a: np.ndarray, title: str) -> str | None:
    if a.ndim != 2 or a.shape[0] < _MIN_SAMPLES or a.shape[1] < 2:
        return None
    if a.shape[0] > _MAX_POINTS:
        idx = np.linspace(0, a.shape[0] - 1, _MAX_POINTS).astype(int)
        a = a[idx]
    a = a.astype(np.float64)
    a = a - a.mean(axis=0, keepdims=True)
    if a.shape[1] >= 3:
        # PCA via SVD — deterministic, no sklearn
        _, _, vt = np.linalg.svd(a, full_matrices=False)
        xy = a @ vt[:2].T
        label = f"{title} — PCA"
    else:
        xy = a
        label = title
    plt = mpl()
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=np.arange(xy.shape[0]),
        s=8,
        cmap="viridis",
        alpha=0.75,
        linewidths=0,
    )
    ax.set_xlabel("PC1" if a.shape[1] >= 3 else "dim 1")
    ax.set_ylabel("PC2" if a.shape[1] >= 3 else "dim 2")
    ax.set_title(f"{label} ({xy.shape[0]}×{a.shape[1]})")
    fig.colorbar(sc, ax=ax, label="sample index")
    fig.tight_layout()
    png = fig_b64(fig)
    plt.close(fig)
    return png
