"""Signal preview — downsampled channel×time slices for viewers.

``preview_channels`` accepts a ``BrainRecording`` (or test double) and
returns ``(names, effective_sfreq, data[ch, t])`` as float32. ``data`` may be
a numpy path (file-backed .npy via mmap), an ndarray, or an MNE path — MNE
reads are cropped + decimated to bound memory. Raises on unsupported payloads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def preview_channels(
    recording: Any, max_channels: int = 24, max_seconds: float = 10.0
) -> tuple[list[str], float, Any]:
    import numpy as np

    data = recording.data
    sfreq = float(recording.sampling_rate or 0.0)
    names = list(recording.channel_names or [])

    if isinstance(data, np.ndarray):
        arr = data
        if arr.ndim == 3:
            arr = arr[0]
        n_ch = arr.shape[-2] if arr.ndim == 2 else arr.shape[0]
        if arr.ndim == 2 and arr.shape[0] != n_ch:
            arr = arr.T
    elif isinstance(data, Path):
        arr, names, sfreq = read_path_preview(data, names, sfreq, max_seconds)
    else:
        raise TypeError(f"Cannot preview recording payload of type {type(data).__name__}")

    if arr.ndim != 2:
        raise ValueError(f"Preview expects 2-D channel x time data, got {arr.shape}")
    n_ch = min(arr.shape[0], max_channels)
    arr = arr[:n_ch]
    names = names[:n_ch] if names else [f"ch{i}" for i in range(n_ch)]

    n_times = arr.shape[1]
    target = int(max_seconds * sfreq) if sfreq else n_times
    if n_times > target:
        step = max(1, n_times // max(1, int(target)))
        arr = arr[:, ::step]
        sfreq = sfreq / step if sfreq else 0.0
    # Bound total points for rendering
    max_pts = 4000
    if arr.shape[1] > max_pts:
        step = int(np.ceil(arr.shape[1] / max_pts))
        arr = arr[:, ::step]
        sfreq = sfreq / step if sfreq else 0.0
    return names, float(sfreq or 0.0), np.asarray(arr, dtype=np.float32)


def read_path_preview(path: Path, names: list[str], sfreq: float, max_seconds: float):
    """Read a bounded preview from a file-backed recording."""
    import numpy as np

    suffix = path.suffix.lower()
    if suffix in (".npy", ".npz"):
        if suffix == ".npz":
            z = np.load(path)
            arr = z[z.files[0]]
        else:
            arr = np.load(path, mmap_mode="r")
        if arr.ndim == 3:
            arr = arr[0]
        return np.asarray(arr, dtype=np.float32), names, sfreq

    # MNE-readable formats — crop to max_seconds before reading data.
    try:
        import mne
    except ImportError as e:
        raise RuntimeError(
            "Previewing this file format requires MNE-Python (install obrian[models])."
        ) from e
    raw = mne.io.read_raw(path, preload=False, verbose="ERROR")
    picks = mne.pick_types(raw.info, meg=True, eeg=True, fnirs=True, seeg=True, ecog=True)
    duration = min(max_seconds, raw.times[-1] if raw.n_times else max_seconds)
    raw.crop(0, duration)
    arr = raw.get_data(picks=picks).astype(np.float32)
    ch_names = [raw.ch_names[i] for i in picks]
    return arr, ch_names or names, float(raw.info["sfreq"])
