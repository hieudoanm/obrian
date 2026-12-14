"""Signal + array figure builders — waveforms, events, overlays, arrays."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from obrian_desktop.core.viz.util import fig_b64, mpl

_MAX_POINTS = 200_000
_MAX_OVERLAY_CH = 8
_MAX_EVENT_MARKS = 24


# -- signal ---------------------------------------------------------------------


def signal_figures(p: Path) -> dict[str, Any]:
    """Waveform (with event markers), Welch spectrum and channel overlay."""
    from obrian_desktop.core.inspect import file_events, read_window
    from obrian_desktop.core.viz import spectral

    win = read_window(p, max_points=4000)
    plt = mpl()
    data = np.asarray(win["data"], dtype=np.float32).reshape(win["rows"], win["cols"])
    t = np.linspace(win["t0"], win["t1"], win["cols"])
    events = [e for e in file_events(p) if win["t0"] <= e["onset_s"] <= win["t1"]][
        : _MAX_EVENT_MARKS * 4
    ]

    figs = [
        {"title": "Waveform", "png_b64": _waveform_fig(p.name, t, data, events, plt)},
        {"title": "Overlay", "png_b64": _overlay_fig(t, data, plt)},
    ]
    spec = spectral.spectral_fig(p)
    if spec:
        figs.append({"title": "Spectrum (Welch PSD)", "png_b64": spec})
    return {
        "figures": figs,
        "channels": win["rows"],
        "sfreq": win["sfreq"],
        "events": len(events),
    }


def _waveform_fig(
    name: str,
    t: np.ndarray,
    data: np.ndarray,
    events: list[dict[str, Any]],
    plt: Any,
) -> str:
    rows = data.shape[0]
    shown = min(rows, 12)
    fig, ax = plt.subplots(figsize=(10, 4))
    span = float(data.max() - data.min()) + 1e-12
    for i in range(shown):
        ax.plot(t, data[i] + i * span, lw=0.6)
    for e in events[:_MAX_EVENT_MARKS]:
        ax.axvline(e["onset_s"], color="#e8a33d", lw=0.8, alpha=0.7)
        if e.get("description"):
            ax.text(
                e["onset_s"],
                ax.get_ylim()[1] * 0.98,
                e["description"][:18],
                fontsize=6,
                color="#e8a33d",
                rotation=90,
                va="top",
            )
    ax.set_title(f"{name} — first {shown} channels" + (f" +{len(events)} events" if events else ""))
    ax.set_xlabel("s")
    fig.tight_layout()
    png = fig_b64(fig)
    plt.close(fig)
    return png


def _overlay_fig(t: np.ndarray, data: np.ndarray, plt: Any) -> str:
    """Up to ``_MAX_OVERLAY_CH`` channels z-normalised on shared axes."""
    rows = min(data.shape[0], _MAX_OVERLAY_CH)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i in range(rows):
        x = data[i].astype(np.float64)
        sd = x.std()
        x = (x - x.mean()) / (sd if sd > 1e-12 else 1.0)
        ax.plot(t, x, lw=0.5, alpha=0.8)
    ax.set_title(f"Overlay — first {rows} channels (z-normalised)")
    ax.set_xlabel("s")
    fig.tight_layout()
    png = fig_b64(fig)
    plt.close(fig)
    return png


# -- arrays ---------------------------------------------------------------------


def array_figures(arrays: dict[str, Any]) -> dict[str, Any]:
    figures = []
    for name, arr in list(arrays.items())[:6]:
        try:
            figures.append({"title": str(name), "png_b64": _array_fig(arr, str(name))})
        except Exception:
            continue
    return {"figures": figures, "count": len(arrays)}


def _array_fig(arr: Any, title: str) -> str:
    plt = mpl()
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
    png = fig_b64(fig)
    plt.close(fig)
    return png
