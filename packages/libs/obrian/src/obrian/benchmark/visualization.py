"""Matplotlib visualisations for ``BenchmarkResult``.

All figures default to a 16:9 canvas (``FIGSIZE_16_9``) so they can be
exported directly for slides/social posts via ``save_figure`` or
``BenchmarkResult.export_figures``. Matplotlib is an optional dependency —
import it lazily and fail with an install hint, never at module import.

These plots show *measurements* (latency, memory, output shape). They make
no claim about scientific model quality.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from obrian.benchmark.exceptions import BenchmarkError

if TYPE_CHECKING:
    from obrian.benchmark.results import BenchmarkResult

#: 16:9 figure size in inches at 100 dpi → 1600×900 px baseline.
FIGSIZE_16_9 = (16.0, 9.0)

_CATEGORY_COLORS = {
    "embedding": "#4C78A8",
    "prediction": "#F58518",
    "reconstruction": "#54A24B",
    "other": "#B279A2",
}


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise BenchmarkError(
            "Benchmark visualisations require matplotlib. "
            "Install with: pip install 'obrian[benchmark]'"
        ) from e
    return plt


def _ok_models(result: BenchmarkResult) -> list:
    return [m for m in result.models if m.status == "ok"]


def _labels(models: list) -> list[str]:
    return [m.model_name or m.model for m in models]


def plot_latency(result: BenchmarkResult, *, figsize: tuple[float, float] = FIGSIZE_16_9, **_: Any):
    """Bar chart of median inference latency per successful model.

    Error bars show ±1 std when ≥2 measured runs exist. Models without
    latency data are listed under the axis, not plotted as zero.
    """
    plt = _plt()
    models = _ok_models(result)
    measured = [m for m in models if m.latency.median is not None]
    fig, ax = plt.subplots(figsize=figsize)
    if not measured:
        ax.text(0.5, 0.5, "No latency measurements", ha="center", va="center")
        ax.set_axis_off()
        return fig
    labels = _labels(measured)
    medians = [m.latency.median for m in measured]
    errs = [(m.latency.std or 0.0) if m.latency.count > 1 else 0.0 for m in measured]
    bars = ax.bar(labels, medians, yerr=errs, capsize=4, color="#4C78A8")
    ax.set_ylabel("median encode latency (s)")
    ax.set_title(f"Inference latency — {result.recording.get('modality', 'recording')}")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    for bar, m in zip(bars, measured, strict=False):
        ax.annotate(
            f"n={m.latency.count}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    skipped = [m.model for m in result.models if m.status != "ok"]
    if skipped:
        ax.text(
            0.99,
            0.02,
            "excluded: " + ", ".join(skipped),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="gray",
        )
    fig.tight_layout()
    return fig


def plot_memory(result: BenchmarkResult, *, figsize: tuple[float, float] = FIGSIZE_16_9, **_: Any):
    """Bar chart of process-RSS delta per model.

    Unavailable measurements are annotated as such — never rendered as 0.
    The y-axis label states the measurement method so readers know the
    numbers are process-wide RSS deltas, not isolated model allocations.
    """
    plt = _plt()
    models = _ok_models(result)
    fig, ax = plt.subplots(figsize=figsize)
    labels = _labels(models)
    values = []
    available = []
    for m in models:
        v = m.memory.value_bytes
        values.append(v / 1e6 if v is not None else 0.0)
        available.append(v is not None)
    colors = ["#4C78A8" if a else "#BBBBBB" for a in available]
    bars = ax.bar(labels, values, color=colors)
    for bar, m, ok in zip(bars, models, available, strict=False):
        if ok:
            ax.annotate(
                f"{m.memory.value_bytes / 1e6:.1f} MB",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        else:
            ax.annotate(
                "n/a",
                xy=(bar.get_x() + bar.get_width() / 2, 0),
                ha="center",
                va="bottom",
                fontsize=8,
                color="gray",
            )
    method = next((m.memory.method for m in models if m.memory.method), "unknown")
    ax.set_ylabel("process RSS delta (MB)")
    ax.set_title(f"Memory — process-wide RSS via {method}")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    fig.tight_layout()
    return fig


def plot_output_dimensions(
    result: BenchmarkResult, *, figsize: tuple[float, float] = FIGSIZE_16_9, **_: Any
):
    """Horizontal bar of each model's primary output dimensionality.

    Bars are coloured by output category (embedding/prediction/
    reconstruction/other) and labelled with the full shape and dtype.
    """
    plt = _plt()
    models = _ok_models(result)
    fig, ax = plt.subplots(figsize=figsize)
    if not models:
        ax.text(0.5, 0.5, "No successful models", ha="center", va="center")
        ax.set_axis_off()
        return fig
    labels = _labels(models)
    dims = []
    colors = []
    for m in models:
        info = m.output_info or {}
        shape = info.get("shape") or []
        dims.append(float(shape[-1]) if shape else 0.0)
        colors.append(_CATEGORY_COLORS.get(info.get("category") or "other", "#999999"))
    y = range(len(models))
    ax.barh(y, dims, color=colors)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlabel("output last-dim size")
    ax.set_title("Output dimensionality by model")
    for i, m in enumerate(models):
        info = m.output_info or {}
        shape = info.get("shape")
        ax.annotate(
            f"{info.get('category', '?')} {tuple(shape) if shape else '?'} "
            f"{info.get('dtype') or ''}".strip(),
            xy=(dims[i], i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in _CATEGORY_COLORS.values()]
    ax.legend(handles, list(_CATEGORY_COLORS), loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_embeddings(
    result: BenchmarkResult,
    *,
    method: str = "pca",
    n_components: int = 2,
    figsize: tuple[float, float] = FIGSIZE_16_9,
    random_state: int | None = None,
    **_: Any,
):
    """Per-model dimensionality reduction of retained embedding outputs.

    ``method="pca"`` uses scikit-learn (optional ``benchmark`` extra).
    ``"umap"`` uses umap-learn (optional). Each model is projected
    *independently* — embeddings from different models live in different
    spaces and are never merged into one scatter. Requires ≥3 output rows
    per model; single-vector outputs cannot be meaningfully projected.
    """
    plt = _plt()
    models = [m for m in _ok_models(result) if (m.output_info or {}).get("category") == "embedding"]
    usable = []
    for m in models:
        emb = _embedding_array(m)
        if emb is not None and emb.shape[0] >= max(3, n_components):
            usable.append((m, emb))
    if not usable:
        raise BenchmarkError(
            "plot_embeddings needs retained embedding outputs with ≥3 rows "
            "per model (run Benchmark with retain_outputs=True on multi-window "
            "data). Single-recording benchmarks produce one embedding vector."
        )
    if method == "pca":
        try:
            from sklearn.decomposition import PCA
        except ImportError as e:
            raise BenchmarkError(
                "method='pca' requires scikit-learn. Install with: pip install 'obrian[benchmark]'"
            ) from e

        def projector(x):
            return PCA(n_components=n_components, random_state=random_state).fit_transform(x)

    elif method == "umap":
        try:
            import umap
        except ImportError as e:
            raise BenchmarkError(
                "method='umap' requires umap-learn. Install with: pip install umap-learn"
            ) from e

        def projector(x):
            return umap.UMAP(n_components=n_components, random_state=random_state).fit_transform(x)

    else:
        raise BenchmarkError(f"Unknown embedding method '{method}'. Use 'pca' or 'umap'.")

    n = len(usable)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
    for ax, (m, emb) in zip(axes.flat, usable, strict=False):
        proj = projector(emb)
        ax.scatter(proj[:, 0], proj[:, 1] if n_components > 1 else proj[:, 0], s=12)
        ax.set_title(f"{m.model_name or m.model} (dim={emb.shape[1]})", fontsize=10)
        ax.set_xlabel(f"{method.upper()}-1")
        if n_components > 1:
            ax.set_ylabel(f"{method.upper()}-2")
    for ax in axes.flat[n:]:
        ax.set_axis_off()
    fig.suptitle(
        f"Embedding projections ({method}, per-model independent) — "
        "visualisation only, not a scientific comparison",
        fontsize=11,
    )
    fig.tight_layout()
    return fig


def _embedding_array(model_result) -> Any:
    """Extract the embeddings array from a retained model output."""
    output = model_result.output or {}
    for key in ("embeddings", "cls_tokens", "mean_patch_embeddings"):
        value = output.get(key)
        if value is not None:
            try:
                import numpy as np
            except ImportError:
                return None
            if hasattr(value, "detach"):
                value = value.detach().cpu()
            arr = np.asarray(value)
            return arr.reshape(arr.shape[0], -1) if arr.ndim > 2 else arr
    return None


def export_figures(
    result: BenchmarkResult,
    directory: str | Path,
    *,
    formats: tuple[str, ...] = ("png", "svg"),
    dpi: int = 150,
) -> list[Path]:
    """Render the standard 16:9 figures and write them to ``directory``.

    Produces ``latency``, ``memory`` and ``output_dimensions`` figures in
    each requested format (``"png"``, ``"svg"``). Figures with no data still
    export (they render an empty-state message) except embeddings, which is
    only attempted when embedding outputs exist.
    """
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    written: list[Path] = []
    figures = [
        ("latency", plot_latency(result)),
        ("memory", plot_memory(result)),
        ("output_dimensions", plot_output_dimensions(result)),
    ]
    if any(
        (m.output_info or {}).get("category") == "embedding"
        and (m.output or {}).get("embeddings") is not None
        for m in result.models
    ):
        try:
            figures.append(("embeddings_pca", plot_embeddings(result, method="pca")))
        except Exception:
            pass  # best-effort figure: sklearn missing, too few rows, or
            # degenerate outputs (e.g. NaN embeddings) — skip silently
    for name, fig in figures:
        for fmt in formats:
            path = out / f"benchmark_{name}.{fmt}"
            with plt.rc_context({"svg.fonttype": "none"}):
                fig.savefig(path, dpi=dpi, bbox_inches="tight", format=fmt)
            written.append(path)
    plt.close("all")
    return written
