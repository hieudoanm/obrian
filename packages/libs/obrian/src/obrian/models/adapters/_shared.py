"""Shared EEG ingestion pipeline for braindecode-family adapters.

Every braindecode adapter needs the same steps: read EEG channels, enforce an
explicit channel selection, resample to the checkpoint's sfreq, scale, and cut
non-overlapping windows. This module owns those steps so adapters only declare
their model-specific constants (n_chans, sfreq, n_times, scaling).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from obrian.core.exceptions import ModelDependencyError, ValidationError
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording


def read_raw(path: Path, preload: bool = True):
    try:
        import mne
    except ImportError as e:
        raise ModelDependencyError(
            f"Reading recordings requires MNE-Python. {install_hint('models')}"
        ) from e
    return mne.io.read_raw(path, preload=preload, verbose="ERROR")


def _use_file(data: BrainRecording) -> bool:
    """True when the recording must be read via MNE from a file path.

    NumPy recordings carry both ``data`` (ndarray) and ``source_path``; the
    array wins so ``.npy`` inputs are not sent to ``mne.io.read_raw``.
    """
    if isinstance(data.data, np.ndarray):
        return False
    return data.source_path is not None or isinstance(data.data, (str, Path))


def channel_picks(raw, kind: str = "eeg") -> list[int]:
    """MNE picks for a channel kind: 'eeg', 'ieeg' (seeg/ecog/dbs) or 'fnirs'."""
    import mne

    if kind == "ieeg":
        return mne.pick_types(raw.info, seeg=True, ecog=True, dbs=True)
    if kind == "meg":
        return mne.pick_types(raw.info, meg=True)
    if kind == "fnirs":
        # Concentration channels only: JungMAE/GeoNIRS/MtReNIRS expect HbO/HbR.
        picks = mne.pick_types(raw.info, fnirs=True)
        types = raw.get_channel_types()
        return [p for p in picks if types[p] in ("hbo", "hbr")]
    return mne.pick_types(raw.info, eeg=True, seeg=False, ecog=False)


def select_channels(names: list[str], channels: list[str]) -> list[int]:
    """Map requested channel names to indices. Explicit subset selection."""
    idx = []
    for c in channels:
        try:
            idx.append(names.index(c))
        except ValueError:
            raise ValidationError(f"Channel '{c}' not in recording. Available: {names}") from None
    return idx


def recording_info(data: BrainRecording, kind: str = "eeg") -> dict[str, Any]:
    """Channel count/names/sfreq without loading data (preload=False)."""
    if _use_file(data):
        path = data.source_path or Path(data.data)
        raw = read_raw(path, preload=False)
        picks = channel_picks(raw, kind)
        return {
            "n_channels": len(picks),
            "channel_names": [raw.ch_names[i] for i in picks],
            "sfreq": raw.info["sfreq"],
        }
    arr = np.asarray(data.data)
    if arr.ndim == 3:
        arr = arr[0]
    n_ch = arr.shape[0] if arr.ndim == 2 else arr.size
    names = data.channel_names or [f"ch{i}" for i in range(n_ch)]
    return {
        "n_channels": n_ch,
        "channel_names": names[:n_ch],
        "sfreq": data.sampling_rate,
    }


def extract_eeg(
    data: BrainRecording,
    kwargs: dict[str, Any],
    n_chans: int | None,
    kind: str = "eeg",
    model_id: str | None = None,
) -> tuple[np.ndarray, list[str], float]:
    """Return (n_chans, n_samples) float32 volts + channel names + sfreq.

    ``n_chans=None`` means any channel count is accepted. Otherwise the count
    must match exactly, or the caller passes ``channels=[names...]``.
    """
    arr, names, sfreq, _, _ = _extract(data, kwargs, n_chans, kind, model_id)
    return arr, names, sfreq


def extract_eeg_locs(
    data: BrainRecording,
    kwargs: dict[str, Any],
    n_chans: int | None,
    kind: str = "eeg",
    model_id: str | None = None,
) -> tuple[np.ndarray, list[str], float, list[np.ndarray] | None]:
    """extract_eeg plus per-channel MNE ``loc`` vectors (None for arrays)."""
    arr, names, sfreq, _, locs = _extract(data, kwargs, n_chans, kind, model_id)
    return arr, names, sfreq, locs


def _extract(
    data: BrainRecording,
    kwargs: dict[str, Any],
    n_chans: int | None,
    kind: str,
    model_id: str | None,
) -> tuple[
    np.ndarray,
    list[str],
    float,
    list[str] | None,
    list[np.ndarray] | None,
]:
    """extract_eeg plus MNE channel types and locs (None for in-memory arrays)."""
    channels = kwargs.get("channels")
    types: list[str] | None = None
    locs: list[np.ndarray] | None = None

    if _use_file(data):
        path = data.source_path or Path(data.data)
        raw = read_raw(path, preload=True)
        raw.pick(channel_picks(raw, kind))
        sfreq = raw.info["sfreq"]
        names = list(raw.ch_names)
        types = raw.get_channel_types()
        if channels is not None:
            idx = select_channels(names, channels)
            raw.pick(idx)
            names = [names[i] for i in idx]
            types = [types[i] for i in idx]
        locs = [np.asarray(ch["loc"], dtype=np.float64) for ch in raw.info["chs"]]
        arr = raw.get_data().astype(np.float32)
    else:
        arr = np.asarray(data.data, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 1:
            arr = arr[None, :]
        names = list(data.channel_names) or [f"ch{i}" for i in range(arr.shape[0])]
        sfreq = require_sfreq(data.sampling_rate, model_id=model_id)
        ct = list(data.channel_types)
        types = ct if ct and len(ct) == arr.shape[0] else None
        positions = list(getattr(data, "channel_positions", None) or [])
        if positions and len(positions) == arr.shape[0]:
            locs = [np.asarray(p, dtype=np.float64) for p in positions]
        if channels is not None:
            idx = select_channels(names, channels)
            arr = arr[idx]
            names = [names[i] for i in idx]
            if types is not None:
                types = [types[i] for i in idx]
            if locs is not None:
                locs = [locs[i] for i in idx]

    if n_chans is not None and arr.shape[0] != n_chans:
        raise ValidationError(
            f"After channel selection got {arr.shape[0]} channels, "
            f"model expects {n_chans}. Pass channels=[...names...] to select "
            f"a subset explicitly."
        )
    if arr.shape[0] == 0:
        raise ValidationError(f"No {kind} channels found in recording.")
    return arr, names, float(sfreq), types, locs


def extract_fnirs(
    data: BrainRecording,
    kwargs: dict[str, Any],
    n_chans: int | None,
    model_id: str | None = None,
) -> tuple[np.ndarray, list[str], float]:
    """HbO/HbR channels paired and interleaved for fNIRS foundation models.

    Returns ``(n_chans, n_samples)`` with rows ``[HbO_1, HbR_1, ...]`` — the
    ``"interleaved"`` layout of braindecode's JungMAE/GeoNIRS/MtReNIRS.
    Channels are paired by name (the chromophore token is stripped to get the
    pair key); MNE channel types take precedence over name matching.
    """
    arr, names, sfreq, types, locs = _extract(data, kwargs, None, "fnirs", model_id)
    arr, names, locs = pair_fnirs_channels(arr, names, types, model_id or "fnirs", locs)
    if n_chans is not None and arr.shape[0] != n_chans:
        raise ValidationError(
            f"After HbO/HbR pairing got {arr.shape[0]} channels "
            f"({arr.shape[0] // 2} pairs), model expects {n_chans}. "
            "Pass channels=[...names...] to select pairs explicitly."
        )
    return arr, names, sfreq


def extract_fnirs_locs(
    data: BrainRecording,
    kwargs: dict[str, Any],
    n_chans: int | None,
    model_id: str | None = None,
) -> tuple[np.ndarray, list[str], float, list[np.ndarray] | None]:
    """extract_fnirs plus per-channel MNE ``loc`` vectors (paired order)."""
    arr, names, sfreq, types, locs = _extract(data, kwargs, None, "fnirs", model_id)
    arr, names, locs = pair_fnirs_channels(arr, names, types, model_id or "fnirs", locs)
    if n_chans is not None and arr.shape[0] != n_chans:
        raise ValidationError(
            f"After HbO/HbR pairing got {arr.shape[0]} channels "
            f"({arr.shape[0] // 2} pairs), model expects {n_chans}. "
            "Pass channels=[...names...] to select pairs explicitly."
        )
    return arr, names, sfreq, locs


_CHROMO_RE = re.compile(r"(?i)(hb_?o|hbo|hb_?r|hbr|oxygenated|deoxygenated)[\s_\-]*")


def _chromophore(name: str, ctype: str | None) -> str | None:
    if ctype == "hbo":
        return "hbo"
    if ctype == "hbr":
        return "hbr"
    low = name.lower()
    if "hbr" in low or "hb_r" in low or "deoxy" in low:
        return "hbr"
    if "hbo" in low or "oxygen" in low:
        return "hbo"
    return None


def pair_fnirs_channels(
    arr: np.ndarray,
    names: list[str],
    types: list[str] | None,
    model_id: str,
    locs: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, list[str], list[np.ndarray] | None]:
    """Order channels as interleaved HbO/HbR pairs, grouped by pair key."""
    pairs: dict[str, dict[str, int]] = {}
    order: list[str] = []
    for i, name in enumerate(names):
        ctype = types[i] if types is not None else None
        chrom = _chromophore(str(name), ctype)
        if chrom is None:
            raise ValidationError(
                f"Cannot tell whether fNIRS channel '{name}' is HbO or HbR "
                f"for model '{model_id}'. Name channels with hbo/hbr or use "
                "an MNE file with hbo/hbr channel types."
            )
        key = _CHROMO_RE.sub("", str(name)).strip().lower() or str(name).lower()
        slot = pairs.setdefault(key, {})
        if chrom in slot:
            raise ValidationError(
                f"Duplicate {chrom} channel for pair '{key}' in model '{model_id}'."
            )
        slot[chrom] = i
        if key not in order:
            order.append(key)

    idx: list[int] = []
    out_names: list[str] = []
    for key in order:
        slot = pairs[key]
        if "hbo" not in slot or "hbr" not in slot:
            raise ValidationError(
                f"fNIRS pair '{key}' is missing one chromophore for model "
                f"'{model_id}' (found {sorted(slot)})."
            )
        for chrom in ("hbo", "hbr"):
            idx.append(slot[chrom])
            out_names.append(f"{names[slot[chrom]]}")
    out_locs = [locs[i] for i in idx] if locs is not None else None
    return arr[idx], out_names, out_locs


def require_sfreq(sfreq: float | None, model_id: str | None = None) -> float:
    """Sampling rate must be a finite positive number — never default it."""
    who = f" for model '{model_id}'" if model_id else ""
    if sfreq is None:
        raise ValidationError(
            f"Recording has no sampling rate{who}. Pass one via the file "
            "header or a .npy.json sidecar (" + '"sampling_rate": <Hz>).'
        )
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValidationError(f"Invalid sampling rate {sfreq}{who}.")
    return float(sfreq)


def resample(arr: np.ndarray, sfreq_from: float, sfreq_to: float) -> np.ndarray:
    """FFT resample along time axis (explicit preprocessing step)."""
    if sfreq_from == sfreq_to:
        return arr
    n_out = int(round(arr.shape[1] * sfreq_to / sfreq_from))
    if n_out <= 0:
        raise ValidationError("Resampling produced an empty signal.")
    try:
        from scipy.signal import resample
    except ImportError as e:
        raise ModelDependencyError(
            "Resampling requires SciPy (installed with 'obrian[models]')"
        ) from e
    return resample(arr, n_out, axis=1).astype(np.float32)


def scale_p95(x: np.ndarray) -> np.ndarray:
    """Per-channel scale by 95th percentile of |x| (OpenEEGBench BIOT norm)."""
    s = np.percentile(np.abs(x), 95, axis=1, keepdims=True)
    s[s == 0] = 1.0
    return (x / s).astype(np.float32)


def scale_uv_div100(x: np.ndarray) -> np.ndarray:
    """Volts -> microvolts / 100 (OpenEEGBench LaBraM/CBraMod norm)."""
    return (x * 1e6 / 100.0).astype(np.float32)


def scale_minmax(x: np.ndarray) -> np.ndarray:
    """Per-channel min-max to [-1, 1] (OpenEEGBench BENDR norm)."""
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    rng = hi - lo
    rng[rng == 0] = 1.0
    return ((x - lo) / rng * 2 - 1).astype(np.float32)


def window(x: np.ndarray, n: int) -> list[np.ndarray]:
    n_win = x.shape[1] // n
    return [x[:, i * n : (i + 1) * n] for i in range(n_win)]


def scale_uv(x: np.ndarray) -> np.ndarray:
    """Volts -> microvolts (EpiNT author preprocessing; model norms internally)."""
    return (x * 1e6).astype(np.float32)


def scale_zscore(x: np.ndarray) -> np.ndarray:
    """Per-channel z-score over the whole recording (mean 0, std 1)."""
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return ((x - mu) / sd).astype(np.float32)


def scale_zscore_clip15(x: np.ndarray) -> np.ndarray:
    """Per-channel z-score over the whole recording, clipped to [-15, 15].

    LaBraM-at-Scale ``molecule`` release normalization
    (``channel_zscore_clip_15``). Scale-invariant, so volts vs microvolts
    input units do not matter.
    """
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return np.clip((x - mu) / sd, -15.0, 15.0).astype(np.float32)


def scale_none(x: np.ndarray) -> np.ndarray:
    """Identity — for models that normalize internally or document raw input."""
    return x.astype(np.float32)


def scale_group_reference(x: np.ndarray) -> np.ndarray:
    """BrainOmni/BrainTokenizer norm: per-timepoint mean across channels of
    one sensor type subtracted (virtual reference), then divided by the
    group's std + 1e-5. For single-modality input all channels form the
    group (``sensortype_wise_normalize`` in the authors' ``factory/utils.py``).
    """
    x = x - x.mean(axis=0, keepdims=True)
    sd = x.std() + 1.0e-5
    return (x / sd).astype(np.float32)


def scale_median_iqr_clip(x: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """Per-channel robust scale: (x - median) / IQR, clipped to [-clip, clip].

    Statistics are fitted per channel over the whole recording (BBL's
    ``data/utils.py`` norm).
    """
    med = np.median(x, axis=1, keepdims=True)
    q75, q25 = np.percentile(x, [75, 25], axis=1)
    iqr = (q75 - q25)[:, None]
    iqr[iqr == 0] = 1.0
    return np.clip((x - med) / iqr, -clip, clip).astype(np.float32)


def notches(x: np.ndarray, sfreq: float, freqs: list[float]) -> np.ndarray:
    """Zero-phase notch filters at each line frequency (scipy iirnotch)."""
    try:
        from scipy.signal import filtfilt, iirnotch
    except ImportError as e:
        raise ModelDependencyError(
            "Notch filtering requires SciPy (installed with 'obrian[models]')"
        ) from e
    out = x
    for f in freqs:
        if f >= sfreq / 2:
            continue
        b, a = iirnotch(f, Q=30.0, fs=sfreq)
        out = filtfilt(b, a, out, axis=1)
    return out.astype(np.float32)


def scale_fnirs_zscore(x: np.ndarray) -> np.ndarray:
    """Z-score per chromophore, pooled over all channels and time points.

    Expects the interleaved ``[HbO_1, HbR_1, ...]`` row layout produced by
    :func:`extract_fnirs`: even rows are HbO, odd rows are HbR. NaN samples are
    excluded from the statistics and preserved in the output (fNIRS models
    such as JungMAE treat NaN as missing data).
    """
    out = x.astype(np.float32).copy()
    for rows in (out[0::2], out[1::2]):
        valid = rows[np.isfinite(rows)]
        if valid.size == 0:
            continue
        mu = valid.mean()
        sd = valid.std()
        if sd == 0:
            sd = 1.0
        rows -= mu
        rows /= sd
    return out


def order_channels_to_vocab(
    arr: np.ndarray,
    names: list[str],
    vocab: list[str],
    model_id: str,
) -> tuple[np.ndarray, list[str]]:
    """Reorder (and subset) channels to a fixed model vocabulary.

    Matching is case-insensitive on stripped names. Every vocab channel must
    be present; extra recording channels are dropped. Returns arr/names in
    vocab order.
    """
    lookup = {str(n).strip().upper(): i for i, n in enumerate(names)}
    missing = [v for v in vocab if v.strip().upper() not in lookup]
    if missing:
        raise ValidationError(
            f"Model '{model_id}' requires channels {missing} "
            f"(of its fixed {len(vocab)}-channel montage); recording has {names}."
        )
    idx = [lookup[v.strip().upper()] for v in vocab]
    return arr[idx], [names[i] for i in idx]


def bandpass(x: np.ndarray, sfreq: float, low: float, high: float) -> np.ndarray:
    """Butterworth band-pass along time (zero-phase, applied post-resample)."""
    try:
        from scipy.signal import butter, sosfiltfilt
    except ImportError as e:
        raise ModelDependencyError(
            "Band-pass filtering requires SciPy (installed with 'obrian[models]')"
        ) from e
    sos = butter(4, [low, high], btype="band", fs=sfreq, output="sos")
    return sosfiltfilt(sos, x, axis=1).astype(np.float32)


def highpass(x: np.ndarray, sfreq: float, low: float) -> np.ndarray:
    """Butterworth high-pass along time (zero-phase, applied post-resample)."""
    try:
        from scipy.signal import butter, sosfiltfilt
    except ImportError as e:
        raise ModelDependencyError(
            "High-pass filtering requires SciPy (installed with 'obrian[models]')"
        ) from e
    sos = butter(4, low, btype="high", fs=sfreq, output="sos")
    return sosfiltfilt(sos, x, axis=1).astype(np.float32)
