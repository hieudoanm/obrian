"""Windowed signal reads — dispatch + full-fidelity extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from obrian_desktop.core.inspect.common import MNE_SUFFIXES, SDK_MEMORY_SUFFIXES
from obrian_desktop.core.inspect.window_mne import extract_mne, mne_window
from obrian_desktop.core.inspect.window_numpy import extract_numpy, numpy_window
from obrian_desktop.core.inspect.window_sdk import extract_sdk, sdk_window


def read_window(
    path: str | Path,
    *,
    modality: str | None = None,
    start_s: float = 0.0,
    stop_s: float | None = None,
    channel_names: list[str] | None = None,
    max_points: int = 4000,
) -> dict[str, Any]:
    """Read a bounded time window for the signal viewer.

    Returns ``{names, sfreq, t0, t1, rows, cols, data}`` where ``data`` is a
    flat row-major float32 list (``rows`` channels × ``cols`` samples,
    column-decimated to ``max_points`` when needed). The returned ``sfreq`` is
    the *effective* rate after decimation and ``t0``/``t1`` the covered
    interval in seconds. Raises ``ValueError`` with a user-readable message
    for unsupported payloads (volumes, unknown rates).
    """
    p = Path(path).expanduser()
    suffix = p.suffix.lower()
    if suffix in (".npy", ".npz"):
        return numpy_window(p, start_s, stop_s, channel_names, max_points)
    if suffix in MNE_SUFFIXES:
        return mne_window(p, start_s, stop_s, channel_names, max_points)
    if suffix in SDK_MEMORY_SUFFIXES:
        return sdk_window(p, start_s, stop_s, channel_names, max_points)
    raise ValueError(f"Cannot read signal data from '{p.suffix}' files.")


def extract_window(
    path: str | Path,
    *,
    start_s: float = 0.0,
    stop_s: float | None = None,
    channel_names: list[str] | None = None,
) -> dict[str, Any]:
    """Full-fidelity (non-decimated) channel×time slice for derived exports.

    Returns ``{data, names, sfreq, t0, t1, units}`` where ``data`` is a
    float32 ``(channels, times)`` ndarray covering ``[start_s, stop_s)``.
    Unlike :func:`read_window` nothing is downsampled — callers must bound
    the window themselves. Raises ``ValueError`` for unsupported payloads.
    """
    p = Path(path).expanduser()
    suffix = p.suffix.lower()
    if suffix in (".npy", ".npz"):
        return extract_numpy(p, start_s, stop_s, channel_names)
    if suffix in MNE_SUFFIXES:
        return extract_mne(p, start_s, stop_s, channel_names)
    if suffix in SDK_MEMORY_SUFFIXES:
        return extract_sdk(p, start_s, stop_s, channel_names)
    raise ValueError(f"Cannot export '{p.suffix}' recordings as derived data.")
