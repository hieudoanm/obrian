"""Array-level signal ops — filtering and referencing on materialised data.

These run on the post-materialisation ``channels × time`` ndarray, after
file-backed recordings have been loaded. Filtering uses
``scipy.signal.sosfiltfilt`` (zero-phase, SOS Butterworth) — the same DSP
core MNE-Python wraps; we avoid a full MNE ``Raw`` round-trip because the
pipeline contract is array-shaped. Every op returns ``(data, meta,
warnings)``; ``meta`` merges into ``recording.metadata`` and ``warnings``
are surfaced in the run log and provenance record.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: ops implemented here — dispatched from ``preprocess.apply_ops``
ARRAY_OPS = {"bandpass", "highpass", "lowpass", "notch", "average_reference", "mark_bad_channels"}

_FILTER_ORDER = 4


def apply_array_op(
    key: str,
    data: np.ndarray,
    sfreq: float | None,
    params: dict[str, Any],
    channel_names: list[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    """Apply one array op. Returns ``(data, metadata_updates, warnings)``."""
    if key in _FILTER_OPS:
        return _filter(key, data, sfreq, params)
    if key == "average_reference":
        return _average_reference(data, channel_names)
    if key == "mark_bad_channels":
        return data, _bad_meta(params), []
    raise ValueError(f"Unknown array op '{key}'")


# -- filters --------------------------------------------------------------------

_FILTER_OPS = {"bandpass", "highpass", "lowpass", "notch"}


def _filter(
    key: str, data: np.ndarray, sfreq: float | None, params: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    if not sfreq or sfreq <= 0:
        raise ValueError(f"{key} requires a known sampling rate")
    nyq = sfreq / 2.0
    freqs = _op_freqs(key, params)
    if freqs is None:
        return data, {}, []
    import scipy.signal as sg

    warns: list[str] = []
    if key == "notch":
        f0, bw = freqs
        if f0 - bw / 2 <= 0 or f0 + bw / 2 >= nyq:
            return data, {}, [f"notch {f0} Hz outside Nyquist — skipped"]
        b, a = sg.iirnotch(f0, Q=f0 / max(bw, 1e-3), fs=sfreq)
        sos = sg.tf2sos(b, a)
    else:
        btype = {"bandpass": "bandpass", "highpass": "highpass", "lowpass": "lowpass"}[key]
        if btype == "bandpass":
            lo, hi = freqs
            wn = [max(0.01, lo), min(nyq - 0.01, hi)]
            if hi >= nyq:
                warns.append(f"bandpass high edge {hi:g} Hz ≥ Nyquist — clamped")
            if not (0 < wn[0] < wn[1] < nyq):
                return data, {}, warns + [f"bandpass {lo}-{hi} Hz outside Nyquist — skipped"]
            sos = sg.butter(_FILTER_ORDER, wn, btype=btype, fs=sfreq, output="sos")
        else:
            f = float(freqs[0])
            if not (0 < f < nyq):
                return data, {}, warns + [f"{key} {f} Hz outside Nyquist — skipped"]
            sos = sg.butter(_FILTER_ORDER, f, btype=btype, fs=sfreq, output="sos")
    out = sg.sosfiltfilt(sos, np.asarray(data, dtype=np.float64), axis=-1)
    return out.astype(np.float32), {}, warns


def _op_freqs(key: str, params: dict[str, Any]) -> tuple[float, ...] | None:
    """Validated (lo, hi) or (f0, bw) tuples; None when params are blank."""

    def num(v: Any) -> float | None:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if f > 0 else None

    if key == "bandpass":
        lo, hi = num(params.get("low_hz")), num(params.get("high_hz"))
        if lo is None and hi is None:
            return None
        return (lo or 0.5, hi or 99.0)
    if key == "highpass":
        f = num(params.get("freq_hz"))
        return (f,) if f else None
    if key == "lowpass":
        f = num(params.get("freq_hz"))
        return (0.0, f) if f else None
    if key == "notch":
        f0, bw = num(params.get("freq_hz")), num(params.get("bandwidth_hz")) or 2.0
        return (f0, bw) if f0 else None
    return None


# -- referencing / bookkeeping ----------------------------------------------------


def _average_reference(
    data: np.ndarray, channel_names: list[str] | None
) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    """Subtract the mean across channels — standard EEG/iEEG average ref."""
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[0] < 2:
        return data, {}, ["average reference needs ≥2 channels — skipped"]
    out = arr - arr.mean(axis=0, keepdims=True)
    meta = {"reference": "average"}
    if channel_names:
        meta["reference_channels"] = len(channel_names)
    return out.astype(np.float32), meta, []


def _bad_meta(params: dict[str, Any]) -> dict[str, Any]:
    names = [n.strip() for n in str(params.get("names", "")).split(",") if n.strip()]
    return {"bad_channels": names} if names else {}
