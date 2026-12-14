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
    channel_types: list[str] | None = None,
    bad_channels: list[str] | None = None,
    modality: str | None = None,
) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    """Apply one array op. Returns ``(data, metadata_updates, warnings)``."""
    if key in _FILTER_OPS:
        return _filter(key, data, sfreq, params)
    if key == "average_reference":
        return _average_reference(
            data, channel_names, channel_types, bad_channels, modality, params
        )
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
    out = _sosfiltfilt(sos, np.asarray(data, dtype=np.float64), sfreq, key, freqs)
    return out.astype(np.float32), {}, warns


#: Per-segment work budget for chunked filtering (~256 MiB of float64
#: intermediate per ``sosfiltfilt`` call, which makes several copies).
_CHUNK_WORK_BYTES = 256 * 1024 * 1024
#: Below this many samples a single ``sosfiltfilt`` call is cheaper.
_MIN_CHUNK = 8192


def _sosfiltfilt(
    sos: Any, data: np.ndarray, sfreq: float, key: str, freqs: tuple[float, ...]
) -> np.ndarray:
    """``sosfiltfilt`` along the last axis, chunked when the array is large.

    ``sosfiltfilt`` is an IIR forward-backward filter: edge transients decay
    over ~``20 / f_min`` seconds where ``f_min`` is the lowest relevant
    frequency. Chunked calls therefore overlap neighbours by that pad and
    keep only the interior — verified equivalent to the global call to
    ~1e-12 (float64 roundoff) in ``test_scientific_ops``. Small arrays and
    filters whose required pad exceeds the segment budget fall back to a
    single call.
    """
    import scipy.signal as sg

    n_times = data.shape[-1]
    lead = max(1, data.size // max(n_times, 1))
    fmin = _filter_fmin(key, freqs)
    pad_s = min(120.0, max(1.0, 20.0 / max(fmin, 0.05)))
    pad = int(np.ceil(pad_s * sfreq))
    seg_samples = int(_CHUNK_WORK_BYTES / (8 * lead))
    chunk = seg_samples - 2 * pad
    if chunk < max(4 * pad, _MIN_CHUNK) or n_times <= chunk + pad:
        return sg.sosfiltfilt(sos, data, axis=-1)

    out = np.empty(data.shape, dtype=np.float64)
    for start in range(0, n_times, chunk):
        lo = max(0, start - pad)
        hi = min(n_times, start + chunk + pad)
        seg = sg.sosfiltfilt(sos, data[..., lo:hi], axis=-1)
        keep = start - lo
        width = min(chunk, n_times - start)
        out[..., start : start + width] = seg[..., keep : keep + width]
    return out


def _filter_fmin(key: str, freqs: tuple[float, ...]) -> float:
    """Lowest frequency governing the filter's edge transient."""
    if key == "notch":
        f0, bw = freqs
        return min(f0 - bw / 2.0, bw)
    return float(freqs[0])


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
        return (f,) if f else None
    if key == "notch":
        f0, bw = num(params.get("freq_hz")), num(params.get("bandwidth_hz")) or 2.0
        return (f0, bw) if f0 else None
    return None


# -- referencing / bookkeeping ----------------------------------------------------

#: MNE channel types eligible to contribute to an average reference.
_REF_ELIGIBLE_TYPES = {"eeg", "seeg", "ecog"}
#: Types that must never enter the reference pool (auxiliary/non-cerebral).
_AUX_TYPES = {
    "eog",
    "ecg",
    "emg",
    "misc",
    "stim",
    "eegref",
    "ref_meg",
    "grad",
    "mag",
    "fnirs",
    "hbo",
    "hbr",
    "other",
    "sys",
    "bpm",
    "respiration",
}


def _average_reference(
    data: np.ndarray,
    channel_names: list[str] | None,
    channel_types: list[str] | None,
    bad_channels: list[str] | None,
    modality: str | None,
    params: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    """Subtract the mean of the reference channels from every channel.

    Reference set resolution order: explicit ``ref_channels`` param →
    eligible EEG-type channels → all channels when types are unknown.
    Marked-bad channels are excluded by default (``exclude_bad=no`` opts
    out); auxiliary channel types never participate. The original data
    is untouched when no valid reference channels remain.
    """
    arr = np.asarray(data, dtype=np.float64)
    n_ch = arr.shape[0] if arr.ndim >= 2 else 0
    if arr.ndim < 2 or n_ch < 2:
        return data, {}, ["average reference needs ≥2 channels — skipped"]
    mod = (modality or "").lower()
    if mod == "meg":
        return data, {}, ["average reference is not valid for MEG — skipped"]

    names = list(channel_names or []) or [f"ch{i}" for i in range(n_ch)]
    types = [str(t).lower() for t in (channel_types or [])]
    if len(types) != n_ch:
        types = [""] * n_ch
    bad = {str(b) for b in (bad_channels or [])}
    exclude_bad = str(params.get("exclude_bad", "yes")).lower() != "no"

    idx = _reference_indices(names, types, bad, exclude_bad, params)
    warns: list[str] = []
    if not idx:
        return data, {}, ["average reference: no valid reference channels remain — skipped"]
    if len(idx) < 2:
        warns.append(
            f"average reference uses only {len(idx)} channel — consider a different reference"
        )

    ref_mean = arr[idx].mean(axis=0, keepdims=True)
    out = arr - ref_mean
    meta: dict[str, Any] = {
        "reference": "average",
        "reference_channels": [names[i] for i in idx],
    }
    excluded = _excluded_channels(names, types, bad, idx, exclude_bad)
    if excluded:
        meta["reference_excluded"] = excluded
    if len(idx) < n_ch:
        meta["reference_note"] = f"mean of {len(idx)}/{n_ch} channels subtracted from all channels"
    return out.astype(np.float32), meta, warns


def _reference_indices(
    names: list[str],
    types: list[str],
    bad: set[str],
    exclude_bad: bool,
    params: dict[str, Any],
) -> list[int]:
    """Indices of channels allowed into the average-reference pool."""
    explicit = [n.strip() for n in str(params.get("ref_channels", "")).split(",") if n.strip()]
    if explicit:
        lookup = {n: i for i, n in enumerate(names)}
        missing = [n for n in explicit if n not in lookup]
        if missing:
            raise ValueError(f"reference channels not found: {missing}. Available: {names}")
        return [lookup[n] for n in explicit]

    types_known = any(types)
    idx: list[int] = []
    for i, (name, ch_type) in enumerate(zip(names, types, strict=True)):
        if ch_type in _AUX_TYPES:
            continue
        if types_known and ch_type not in _REF_ELIGIBLE_TYPES:
            continue
        if exclude_bad and name in bad:
            continue
        idx.append(i)
    return idx


def _excluded_channels(
    names: list[str],
    types: list[str],
    bad: set[str],
    idx: list[int],
    exclude_bad: bool,
) -> dict[str, list[str]]:
    """Channels kept out of the reference pool, grouped by reason."""
    chosen = set(idx)
    out: dict[str, list[str]] = {}
    aux = [n for n, t in zip(names, types, strict=True) if t in _AUX_TYPES]
    if aux:
        out["auxiliary"] = aux
    if exclude_bad:
        marked = [n for n in names if n in bad and names.index(n) not in chosen]
        if marked:
            out["bad"] = marked
    return out


def _bad_meta(params: dict[str, Any]) -> dict[str, Any]:
    names = [n.strip() for n in str(params.get("names", "")).split(",") if n.strip()]
    return {"bad_channels": names} if names else {}
