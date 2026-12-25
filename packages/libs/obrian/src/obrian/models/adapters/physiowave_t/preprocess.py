"""PhysioWave-T signal chain — mirrors physiowave/eeg_c1/preprocess.py.

Order is the authors': units->uV, linear detrend, mains notch, 0.5 Hz
high-pass, polyphase resample, slot mapping, windowing, per-window
per-channel z-score clipped at ±20 sigma. Padded slots stay exactly zero.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np

NOTCH_HZ = 60.0
NOTCH_HARMONICS = 2
NOTCH_Q = 30.0
HIGHPASS_HZ = 0.5
CLIP_SIGMA = 20.0
ZSCORE_EPS = 1e-6
TARGET_SFREQ = 256
N_CHANNELS = 19
WINDOW = 1024  # 4 s at 256 Hz
DEFAULT_FILENAME = "pretrain_eeg_c1_moe_best.pth"


def polyphase_resample(x: np.ndarray, fs_in: float, fs_out: int = TARGET_SFREQ) -> np.ndarray:
    """scipy.signal.resample_poly with the authors' Fraction ratio."""
    if abs(fs_in - fs_out) < 1e-9:
        return x
    from scipy.signal import resample_poly

    ratio = Fraction(int(round(fs_out)), int(round(fs_in))).limit_denominator(1000)
    return resample_poly(x, ratio.numerator, ratio.denominator, axis=-1)


def notch(x: np.ndarray, fs: float) -> np.ndarray:
    """IIR notch at 60 Hz and harmonics below Nyquist (Q=30, zero-phase)."""
    from scipy.signal import filtfilt, iirnotch

    y = x
    for k in range(1, NOTCH_HARMONICS + 1):
        f0 = NOTCH_HZ * k
        if f0 >= fs / 2:
            break
        b, a = iirnotch(f0, NOTCH_Q, fs)
        y = filtfilt(b, a, y, axis=-1)
    return y


def highpass(x: np.ndarray, fs: float) -> np.ndarray:
    """Zero-phase Butterworth high-pass at 0.5 Hz (drift only, no band-pass)."""
    from scipy.signal import butter, filtfilt

    b, a = butter(4, HIGHPASS_HZ / (fs / 2.0), btype="highpass")
    return filtfilt(b, a, x, axis=-1)


def detrend(x: np.ndarray) -> np.ndarray:
    """Per-channel linear detrend."""
    from scipy.signal import detrend as _detrend

    return _detrend(x, axis=-1, type="linear")


def map_to_slots(
    arr: np.ndarray, ch_names: list[str], slots: list[str], normalize
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    """``[C_src, T] -> [n_slots, T]`` by normalized name; never by position.

    Returns (placed, valid_mask, matched, dropped, empty_slots).
    """
    want = {normalize(s): i for i, s in enumerate(slots)}
    out = np.zeros((len(slots), arr.shape[1]), dtype=np.float64)
    valid = np.zeros(len(slots), dtype=bool)
    matched: list[str] = []
    dropped: list[str] = []
    taken: set[int] = set()
    for row, name in enumerate(ch_names):
        slot = want.get(normalize(str(name)))
        if slot is None or slot in taken:
            dropped.append(str(name))
            continue
        taken.add(slot)
        out[slot] = arr[row]
        valid[slot] = True
        matched.append(f"{name}->{slots[slot]}")
    missing = [slots[i] for i in range(len(slots)) if not valid[i]]
    return out, valid, matched, dropped, missing


def zscore_clip_windows(w: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per window, per valid channel: z-score then clip ±CLIP_SIGMA.

    ``w`` is ``[n_windows, n_channels, window]``; invalid slots -> 0.
    """
    out = w.astype(np.float32, copy=True)
    v = np.asarray(valid, dtype=bool)
    mu = out[:, v, :].mean(axis=-1, keepdims=True)
    sd = out[:, v, :].std(axis=-1, keepdims=True)
    z = (out[:, v, :] - mu) / np.maximum(sd, ZSCORE_EPS)
    out[:, v, :] = np.clip(z, -CLIP_SIGMA, CLIP_SIGMA)
    out[:, ~v, :] = 0.0
    return out


def preprocessing_record(
    *,
    sfreq: float,
    ch_names: list[str],
    explicit_channels: bool,
    n_samples: int,
    n_windows: int,
    matched: list[str],
    dropped: list[str],
    missing: list[str],
) -> dict[str, Any]:
    """PreprocessingRecord dict for one encode call."""
    from obrian.core.preprocessing import (
        ChannelSelection,
        PreprocessingRecord,
        Resampling,
        Scaling,
        window_stats,
    )

    wstats = window_stats(n_samples, WINDOW)
    wstats.n_windows = n_windows
    wstats.duration_s = WINDOW / TARGET_SFREQ
    return PreprocessingRecord(
        resampling=Resampling(
            from_hz=sfreq,
            to_hz=float(TARGET_SFREQ),
            method="scipy.signal.resample_poly (polyphase, anti-aliased)",
            applied=sfreq != TARGET_SFREQ,
        ),
        scaling=Scaling(
            method="zscore_clip",
            scope="per_channel",
            params={"clip_sigma": CLIP_SIGMA, "eps": ZSCORE_EPS},
        ),
        normalization=(
            "V->uV, linear detrend, 60 Hz+harmonics notch Q=30, "
            "0.5 Hz high-pass, slot-mapped 19ch 10-20, per-window "
            "per-channel z-score clipped ±20 sigma"
        ),
        filters=[
            {"type": "detrend", "mode": "linear"},
            {
                "type": "notch",
                "frequencies_hz": [
                    f
                    for f in (NOTCH_HZ * k for k in range(1, NOTCH_HARMONICS + 1))
                    if f < sfreq / 2
                ],
                "method": "scipy.signal iirnotch Q=30 filtfilt",
                "applied_at_hz": sfreq,
            },
            {
                "type": "highpass",
                "low_hz": HIGHPASS_HZ,
                "method": "scipy.signal butter(4) filtfilt",
                "applied_at_hz": sfreq,
            },
        ],
        channels=ChannelSelection(
            names=[str(n) for n in ch_names],
            count=len(ch_names),
            mode="explicit" if explicit_channels else "default",
        ),
        windowing=wstats,
        geometry=(
            "channels mapped by name onto the fixed 19-slot 10-20 "
            "montage; unmapped channels dropped, empty slots zero-filled"
        ),
        notes=[
            f"slot-mapped channels: {matched}",
            f"dropped (no slot): {dropped or 'none'}",
            f"empty slots (zero-filled): {missing or 'none'}",
        ],
    ).to_dict()
