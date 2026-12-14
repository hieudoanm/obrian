"""Visualization Studio core — render files/results to PNG figures.

Dispatches on file type:

- ``.obrian`` bundles → ``BenchmarkResult`` latency/memory/output figures
  or ``BrainResult`` output arrays (loaded via ``DesktopSDK``, never
  ``import obrian`` here — the SDK boundary rule applies).
- ``.npz``/``.npy`` → per-array line/heatmap/histogram + PCA embedding
  figures; recordings with an ``sfreq`` sidecar also get signal figures.
- Signal recordings → decimated waveform (with event markers), Welch
  spectrum and a normalised multi-channel overlay.

All figures are matplotlib PNGs returned base64-encoded — QML only ever
sees ``{title, png_b64}`` dicts. Matplotlib is imported lazily.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from obrian_desktop.core.inspect.common import MNE_SUFFIXES
from obrian_desktop.core.viz import brain, embeddings, figures
from obrian_desktop.core.viz.util import fig_b64 as fig_b64
from obrian_desktop.core.viz.util import mpl as mpl

_MAX_FIGURES = 6

_SIGNAL_SUFFIXES = {
    ".fif",
    ".edf",
    ".bdf",
    ".vhdr",
    ".snirf",
    ".nir",
    ".hdr",
}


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
                return {"ok": True, "kind": "signal", **figures.signal_figures(p)}
            arrays = _load_arrays(p)
            arr = figures.array_figures(arrays)
            return {
                "ok": True,
                "kind": "array",
                "figures": arr["figures"] + embeddings.embedding_figures(arrays),
                "count": arr["count"],
            }
        if p.suffix.lower() in _SIGNAL_SUFFIXES:
            rep = {"ok": True, "kind": "signal", **figures.signal_figures(p)}
            if p.suffix.lower() in MNE_SUFFIXES:
                rep["figures"] += brain.brain_figures(p)
            return rep
        return {"ok": False, "error": f"Nothing to visualise in '{p.suffix}' files."}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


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
        "figures": figures.array_figures(arrays)["figures"] + embeddings.embedding_figures(arrays),
    }


def _has_sfreq_sidecar(p: Path) -> bool:
    sidecar = p.with_suffix(p.suffix + ".json")
    try:
        return sidecar.is_file() and "sampling_rate" in json.loads(sidecar.read_text())
    except (OSError, ValueError):
        return False


def _load_arrays(p: Path) -> dict[str, Any]:
    import numpy as np

    obj = np.load(p)
    if isinstance(obj, np.lib.npyio.NpzFile):
        return {k: obj[k] for k in obj.files[:_MAX_FIGURES]}
    return {"data": np.asarray(obj)}
