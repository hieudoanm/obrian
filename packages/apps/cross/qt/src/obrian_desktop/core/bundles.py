"""``.obrian`` bundle loading + figure rendering — obrian-touching helpers
used by ``DesktopSDK`` (Visualization Studio). Worker threads only."""

from __future__ import annotations

import base64
import io
import zipfile
from pathlib import Path
from typing import Any


def load_bundle(path: str | Path) -> tuple[str, Any]:
    """Load a ``.obrian`` bundle → ``("benchmark", BenchmarkResult)`` or
    ``("result", BrainResult)``. Raises on invalid bundles."""
    p = Path(path)
    with zipfile.ZipFile(p) as zf:
        if "benchmark.json" in zf.namelist():
            from obrian.benchmark.results import BenchmarkResult

            return "benchmark", BenchmarkResult.load(p)
    from obrian import BrainResult

    return "result", BrainResult.load(p)


def result_arrays(result: Any) -> dict[str, Any]:
    """Array outputs of a ``BrainResult`` as ``{name: ndarray}``."""
    import numpy as np

    out = result.output
    items = out.items() if isinstance(out, dict) else [("output", out)]
    arrays = {}
    for name, v in items:
        if hasattr(v, "detach"):
            v = v.detach().cpu().numpy()
        if isinstance(v, np.ndarray):
            arrays[str(name)] = v
    return arrays


def benchmark_figures(result: Any, max_figures: int = 6) -> list[dict[str, str]]:
    """Latency/memory/output-dimension PNGs for a ``BenchmarkResult``."""
    import matplotlib

    matplotlib.use("Agg")
    from obrian.benchmark import visualization as bv

    figures = []
    for title, fn in (
        ("Latency", bv.plot_latency),
        ("Memory", bv.plot_memory),
        ("Output dimensions", bv.plot_output_dimensions),
    ):
        try:
            fn(result)
            figures.append({"title": title, "png_b64": _gcf_b64()})
        except Exception:
            continue
        if len(figures) >= max_figures:
            break
    return figures


def _gcf_b64() -> str:
    import matplotlib.pyplot as plt

    fig = plt.gcf()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")
