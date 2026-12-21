"""Windowed reads for NumPy recordings (.npy/.npz + .json sidecar)."""

from __future__ import annotations

from pathlib import Path

from obrian_desktop.core.inspect.common import sidecar
from obrian_desktop.core.inspect.window_core import channel_index, finish_window, window_bounds


def numpy_window(
    path: Path,
    start_s: float,
    stop_s: float | None,
    channel_names: list[str] | None,
    max_points: int,
) -> dict:
    import numpy as np

    if path.suffix.lower() == ".npz":
        z = np.load(path)
        arr = z[z.files[0]]
    else:
        arr = np.load(path, mmap_mode="r")
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(
            f"This recording is {arr.ndim}-D (e.g. a volumetric fMRI array) — "
            "there is no channel×time signal to display."
        )
    meta = sidecar(path)
    all_names = list(meta.get("channel_names") or [])
    sfreq = meta.get("sampling_rate")
    if not isinstance(sfreq, (int, float)) or sfreq <= 0:
        raise ValueError(
            "Sampling rate is unknown — windowed reading needs it. "
            "Add a 'sampling_rate' key to the .json sidecar or use an MNE format."
        )
    sfreq = float(sfreq)
    n_times = arr.shape[1]
    i0, i1, step = window_bounds(n_times, sfreq, start_s, stop_s, max_points)
    # Strided column slice first (a view), then fancy channel indexing copies
    # only the decimated window — never the whole file.
    window = arr[:, i0:i1:step]
    idx = channel_index(arr.shape[0], all_names, channel_names)
    sel = np.asarray(window[idx], dtype=np.float32)
    out_names = [all_names[i] if i < len(all_names) else f"ch{i}" for i in idx]
    return finish_window(sel, out_names, sfreq, i0 / sfreq, step)


def extract_numpy(
    path: Path,
    start_s: float,
    stop_s: float | None,
    channel_names: list[str] | None,
) -> dict:
    """Full-fidelity (non-decimated) channel×time slice for derived exports."""
    import numpy as np

    if path.suffix.lower() == ".npz":
        z = np.load(path)
        arr = z[z.files[0]]
    else:
        arr = np.load(path, mmap_mode="r")
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(
            f"This recording is {arr.ndim}-D — only channel×time arrays "
            "can be exported as derived recordings."
        )
    meta = sidecar(path)
    all_names = list(meta.get("channel_names") or [])
    sfreq = meta.get("sampling_rate")
    if not isinstance(sfreq, (int, float)) or sfreq <= 0:
        raise ValueError("Sampling rate is unknown; cannot define a time window.")
    sfreq = float(sfreq)
    # Full fidelity — no column decimation (max_points >> any real span).
    i0, i1, _ = window_bounds(arr.shape[1], sfreq, start_s, stop_s, 1 << 40)
    idx = channel_index(arr.shape[0], all_names, channel_names)
    data = np.asarray(arr[idx, i0:i1], dtype=np.float32)
    names = [all_names[i] if i < len(all_names) else f"ch{i}" for i in idx]
    units = meta.get("units") if isinstance(meta.get("units"), str) else None
    return {
        "data": data,
        "names": names,
        "sfreq": sfreq,
        "t0": i0 / sfreq,
        "t1": i1 / sfreq,
        "units": units,
    }
