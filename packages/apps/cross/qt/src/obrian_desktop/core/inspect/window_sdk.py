"""Windowed reads for in-memory SDK formats (xdf/neo/nwb).

These formats materialise the whole signal on load — there is no lazy
on-disk reader — so the window is sliced out of the loaded array. The
memory cost is inherent to the formats, not to the windowing.
"""

from __future__ import annotations

from pathlib import Path

from obrian_desktop.core.inspect.window_core import channel_index, finish_window, window_bounds


def _load(path: Path):
    try:
        from obrian.data.formats import load_recording
    except ImportError as e:
        raise ValueError("Reading this format requires the obrian SDK.") from e
    try:
        return load_recording(path)
    except Exception as e:
        raise ValueError(str(e)) from e


def sdk_window(
    path: Path,
    start_s: float,
    stop_s: float | None,
    channel_names: list[str] | None,
    max_points: int,
) -> dict:
    import numpy as np

    rec = _load(path)
    arr = np.asarray(rec.data)
    if arr.ndim != 2:
        raise ValueError(
            f"This recording is {arr.ndim}-D — there is no channel×time signal to display."
        )
    sfreq = rec.sampling_rate
    if not isinstance(sfreq, (int, float)) or sfreq <= 0:
        raise ValueError(
            "Sampling rate is unknown — windowed reading needs it. "
            "This file carries no usable rate or timestamps."
        )
    sfreq = float(sfreq)
    all_names = list(rec.channel_names or [])
    i0, i1, step = window_bounds(arr.shape[1], sfreq, start_s, stop_s, max_points)
    idx = channel_index(arr.shape[0], all_names, channel_names)
    sel = np.asarray(arr[idx, i0:i1:step], dtype=np.float32)
    out_names = [all_names[i] if i < len(all_names) else f"ch{i}" for i in idx]
    return finish_window(sel, out_names, sfreq, i0 / sfreq, step)


def extract_sdk(
    path: Path,
    start_s: float,
    stop_s: float | None,
    channel_names: list[str] | None,
) -> dict:
    """Full-fidelity (non-decimated) channel×time slice for derived exports."""
    import numpy as np

    rec = _load(path)
    arr = np.asarray(rec.data)
    if arr.ndim != 2:
        raise ValueError(
            f"This recording is {arr.ndim}-D — only channel×time arrays "
            "can be exported as derived recordings."
        )
    sfreq = rec.sampling_rate
    if not isinstance(sfreq, (int, float)) or sfreq <= 0:
        raise ValueError("Sampling rate is unknown; cannot define a time window.")
    sfreq = float(sfreq)
    all_names = list(rec.channel_names or [])
    i0, i1, _ = window_bounds(arr.shape[1], sfreq, start_s, stop_s, 1 << 40)
    idx = channel_index(arr.shape[0], all_names, channel_names)
    data = np.asarray(arr[idx, i0:i1], dtype=np.float32)
    names = [all_names[i] if i < len(all_names) else f"ch{i}" for i in idx]
    return {
        "data": data,
        "names": names,
        "sfreq": sfreq,
        "t0": i0 / sfreq,
        "t1": i1 / sfreq,
        "units": rec.units if isinstance(rec.units, str) else None,
    }
