"""Visualization Studio core — render files/results to PNG figures.

Dispatches on file type:

- ``.obrian`` bundles → ``BenchmarkResult`` latency/memory/output figures
  or ``BrainResult`` output arrays (loaded via ``DesktopSDK``, never
  ``import obrian`` here — the SDK boundary rule applies).
- ``.npz``/``.npy`` → per-array line/heatmap/histogram figures.
- Signal recordings → decimated waveform preview via ``core.inspect``.

All figures are matplotlib PNGs returned base64-encoded — QML only ever
sees ``{title, png_b64}`` dicts. Matplotlib is imported lazily.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

_MAX_FIGURES = 6
_MAX_POINTS = 200_000


def visualize(path: str | Path, sdk: Any = None) -> dict[str, Any]:
    """Render ``path`` into a list of PNG figures. Never raises — errors
    come back as ``{"ok": False, "error": ...}``. ``sdk`` is required for
    ``.obrian`` bundles (the obrian boundary)."""
    p = Path(path).expanduser()
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {p}"}
    try:
        if p.suffix == ".obrian":
            if sdk is None:
                return {"ok": False, "error": ".obrian bundles need the SDK context"}
            return _visualize_bundle(p, sdk)
        if p.suffix in (".npz", ".npy"):
            if _has_sfreq_sidecar(p):
                return {"ok": True, "kind": "signal", **_signal_figures(p)}
            return {"ok": True, "kind": "array", **_array_figures(_load_arrays(p))}
        if p.suffix.lower() in _SIGNAL_SUFFIXES:
            return {"ok": True, "kind": "signal", **_signal_figures(p)}
        return {"ok": False, "error": f"Nothing to visualise in '{p.suffix}' files."}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


_SIGNAL_SUFFIXES = {
    ".fif",
    ".edf",
    ".bdf",
    ".vhdr",
    ".snirf",
    ".nir",
    ".hdr",
}


def _has_sfreq_sidecar(p: Path) -> bool:
    sidecar = p.with_suffix(p.suffix + ".json")
    try:
        return sidecar.is_file() and "sampling_rate" in json.loads(sidecar.read_text())
    except (OSError, ValueError):
        return False


# -- dispatch -------------------------------------------------------------------


def _visualize_bundle(p: Path, sdk: Any) -> dict[str, Any]:
    kind, obj = sdk.load_bundle(p)
    if kind == "benchmark":
        return {
            "ok": True,
            "kind": "benchmark",
            "status": obj.status,
            "models": len(obj.models),
            "figures": sdk.benchmark_figures(obj),
        }
    arrays = sdk.result_arrays(obj)
    return {
        "ok": True,
        "kind": "result",
        "model": obj.model,
        "figures": _array_figures(arrays)["figures"],
    }


def _signal_figures(p: Path) -> dict[str, Any]:
    from obrian_desktop.core.inspect import read_window

    win = read_window(p, max_points=4000)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    data = np.asarray(win["data"], dtype=np.float32).reshape(win["rows"], win["cols"])
    t = np.linspace(win["t0"], win["t1"], win["cols"])
    fig, ax = plt.subplots(figsize=(10, 4))
    shown = min(win["rows"], 12)
    span = float(data.max() - data.min()) + 1e-12
    for i in range(shown):
        ax.plot(t, data[i] + i * span, lw=0.6)
    ax.set_title(f"{p.name} — first {shown} channels")
    ax.set_xlabel("s")
    fig.tight_layout()
    png = _fig_b64(fig)
    plt.close(fig)
    return {
        "figures": [{"title": "Waveform", "png_b64": png}],
        "channels": win["rows"],
        "sfreq": win["sfreq"],
    }


# -- arrays ---------------------------------------------------------------------


def _load_arrays(p: Path) -> dict[str, Any]:
    import numpy as np

    obj = np.load(p)
    if isinstance(obj, np.lib.npyio.NpzFile):
        return {k: obj[k] for k in obj.files[:_MAX_FIGURES]}
    return {"data": np.asarray(obj)}


def _array_figures(arrays: dict[str, Any]) -> dict[str, Any]:
    figures = []
    for name, arr in list(arrays.items())[:_MAX_FIGURES]:
        try:
            figures.append({"title": str(name), "png_b64": _array_fig(arr, str(name))})
        except Exception:
            continue
    return {"figures": figures, "count": len(arrays)}


def _array_fig(arr: Any, title: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    a = np.asarray(arr)
    if a.size > _MAX_POINTS:
        flat = a.ravel()
        step = max(1, flat.size // _MAX_POINTS)
        a = flat[::step]
    fig, ax = plt.subplots(figsize=(8, 4))
    if a.ndim == 1:
        ax.plot(a, lw=0.6)
    elif a.ndim == 2:
        ax.imshow(a, aspect="auto", cmap="viridis", interpolation="nearest")
    else:
        ax.hist(np.asarray(a, dtype=np.float64).ravel()[:_MAX_POINTS], bins=64)
    ax.set_title(title)
    fig.tight_layout()
    png = _fig_b64(fig)
    plt.close(fig)
    return png


# -- helpers --------------------------------------------------------------------


def _fig_b64(fig: Any) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode("ascii")
