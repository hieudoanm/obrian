"""Welch PSD spectrum figure for signal files (bounded window)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from obrian_desktop.core.viz.util import fig_b64, mpl

_MAX_SECONDS = 120.0
_MAX_CHANNELS = 24
_NPERSEG = 256


def spectral_fig(path: str | Path) -> str | None:
    """Mean + per-channel Welch PSD PNG, or ``None`` when unavailable."""
    try:
        return _build(path)
    except Exception:
        return None


def _build(path: Path) -> str | None:
    import scipy.signal as sg

    from obrian_desktop.core.inspect import inspect_file, read_window

    meta = inspect_file(path)
    if not meta.get("ok") or not meta.get("sfreq"):
        return None
    duration = meta.get("duration_s") or meta.get("n_samples", 0) / meta["sfreq"]
    stop = min(duration, _MAX_SECONDS) if duration else _MAX_SECONDS
    win = read_window(
        path,
        start_s=0.0,
        stop_s=stop,
        max_points=1 << 22,  # effectively un-decimated for ≤120 s windows
    )
    data = np.asarray(win["data"], dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]
    data = data[:_MAX_CHANNELS]
    sfreq = float(win["sfreq"])
    nperseg = min(_NPERSEG, data.shape[1])
    freqs, psd = sg.welch(data, fs=sfreq, nperseg=nperseg, axis=-1)
    mean_psd = psd.mean(axis=0)

    plt = mpl()
    fig, ax = plt.subplots(figsize=(8, 4))
    for row in psd:
        ax.semilogy(freqs, row, lw=0.4, alpha=0.25, color="#4f8ff7")
    ax.semilogy(freqs, mean_psd, lw=1.4, color="#e8a33d", label="mean")
    ax.set_xlabel("Hz")
    ax.set_ylabel("PSD")
    ax.set_title(
        f"Welch PSD — {data.shape[0]} ch, {stop:.0f} s" + (f" @ {sfreq:g} Hz" if sfreq else "")
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    png = fig_b64(fig)
    plt.close(fig)
    return png
