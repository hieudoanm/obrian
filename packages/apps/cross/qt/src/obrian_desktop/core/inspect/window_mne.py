"""Windowed reads for MNE recordings (.fif/.edf/.bdf/.vhdr/.snirf/.nir/.hdr)."""

from __future__ import annotations

from pathlib import Path

from obrian_desktop.core.inspect.common import CHANNEL_UNIT
from obrian_desktop.core.inspect.window_core import finish_window


def mne_raw(path: Path):
    import mne

    return mne.io.read_raw(path, preload=False, verbose="ERROR")


def mne_signal_picks(raw, channel_names: list[str] | None):
    """Channel indices (into raw.ch_names) for the picked signal channels."""
    import mne

    picks = mne.pick_types(raw.info, meg=True, eeg=True, fnirs=True, seeg=True, ecog=True)
    if not channel_names:
        return [int(i) for i in picks]
    pos = {raw.ch_names[i]: i for i in picks}
    idx = [pos[n] for n in channel_names if n in pos]
    if not idx:
        raise ValueError("None of the selected channels exist in this recording.")
    return idx


def mne_window(
    path: Path,
    start_s: float,
    stop_s: float | None,
    channel_names: list[str] | None,
    max_points: int,
) -> dict:
    import mne
    import numpy as np

    raw = mne_raw(path)
    try:
        sfreq = float(raw.info["sfreq"])
        duration = float(raw.times[-1]) if raw.n_times else 0.0
        t0c = max(0.0, min(start_s, duration))
        t1c = duration if stop_s is None else max(t0c, min(stop_s, duration))
        if t1c <= t0c:
            raise ValueError(
                f"Requested window [{start_s}, {stop_s}) s is outside the "
                f"recording (duration {duration:.2f} s)."
            )
        raw.crop(t0c, t1c)
        picks = mne.pick_types(raw.info, meg=True, eeg=True, fnirs=True, seeg=True, ecog=True)
        picked_names = [raw.ch_names[i] for i in picks]
        if channel_names:
            wanted = [n for n in channel_names if n in picked_names]
            idx = [picked_names.index(n) for n in wanted]
        else:
            idx = list(range(len(picked_names)))
        if not idx:
            raise ValueError("None of the selected channels exist in this recording.")
        names = [picked_names[i] for i in idx]
        # Read the crop, then decimate columns in memory (the crop is already
        # bounded by the requested window).
        data = raw.get_data(picks=[int(picks[i]) for i in idx])
        n_times = data.shape[1]
        step = max(1, int(np.ceil(n_times / max(1, max_points))))
        data = data[:, ::step]
        return finish_window(data, names, sfreq, t0c, step)
    finally:
        raw.close()


def extract_mne(
    path: Path,
    start_s: float,
    stop_s: float | None,
    channel_names: list[str] | None,
) -> dict:
    import numpy as np

    raw = mne_raw(path)
    try:
        sfreq = float(raw.info["sfreq"])
        duration = float(raw.times[-1]) if raw.n_times else 0.0
        t0 = max(0.0, min(start_s, duration))
        t1 = duration if stop_s is None else max(t0, min(stop_s, duration))
        if t1 <= t0:
            raise ValueError(
                f"Requested window [{start_s}, {stop_s}) s is outside the "
                f"recording (duration {duration:.2f} s)."
            )
        raw.crop(t0, t1)
        picks = mne_signal_picks(raw, channel_names)
        names = [raw.ch_names[i] for i in picks]
        data = raw.get_data(picks=picks).astype(np.float32)
        units = {
            u for u in (CHANNEL_UNIT.get(raw.get_channel_types(picks=[i])[0], "") for i in picks)
        }
        return {
            "data": data,
            "names": names,
            "sfreq": sfreq,
            "t0": t0,
            "t1": t1,
            "units": units.pop() if len(units) == 1 else None,
        }
    finally:
        raw.close()
