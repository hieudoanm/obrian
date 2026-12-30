"""XDF (Extensible Data Format / Lab Streaming Layer) ingestion.

XDF files multiplex several streams (physiology, markers, video …). The
loader picks exactly one physiological stream — never silently merging or
resampling across streams — and loads it in memory as an array-backed
BrainRecording. XDF timestamps are often jittered (irregular sampling);
the loader never interpolates: it reports the effective rate and jitter
statistics as metadata instead.
"""

from __future__ import annotations

from pathlib import Path

from obrian.core.exceptions import ValidationError
from obrian.data.recording import BrainRecording

#: LSL stream types that carry brain physiology (case-insensitive).
_TYPE_TO_MODALITY = {
    "eeg": "eeg",
    "meg": "meg",
    "ieeg": "ieeg",
    "seeg": "ieeg",
    "ecog": "ieeg",
    "fnirs": "fnirs",
    "nirs": "fnirs",
}


def load_xdf(path: Path, modality: str | None) -> BrainRecording:
    try:
        import numpy as np
    except ImportError as e:  # pragma: no cover - numpy is a base dep
        raise ValidationError("Reading XDF requires NumPy.") from e
    try:
        import pyxdf
    except ImportError as e:
        from obrian.core.release import install_hint

        raise ValidationError(f"Reading XDF files requires pyxdf. {install_hint('xdf')}") from e
    try:
        streams, _header = pyxdf.load_xdf(str(path), verbose=False)
    except Exception as e:
        raise ValidationError(f"Cannot read {path.name} as XDF data: {e}") from e
    if not streams:
        raise ValidationError(f"{path.name} contains no streams.")

    candidates = []
    for stream in streams:
        info = stream.get("info", {})
        stype = str(_first(info.get("type")) or "")
        mod = _TYPE_TO_MODALITY.get(stype.lower())
        if mod is not None:
            candidates.append((stream, mod, stype))
    if not candidates:
        types = [str(_first(s.get("info", {}).get("type")) or "?") for s in streams]
        raise ValidationError(
            f"{path.name} has no physiological stream (EEG/MEG/iEEG/fNIRS). "
            f"Stream types found: {types or 'none'}."
        )
    if len(candidates) > 1:
        desc = [
            f"{_first(s.get('info', {}).get('name')) or '?'} (type {t})" for s, _m, t in candidates
        ]
        raise ValidationError(
            f"{path.name} carries multiple physiological streams: {desc}. "
            "Ingestion never merges streams — extract the one you want first "
            "(e.g. with mne.io.read_raw or pyxdf directly)."
        )
    stream, detected, stype = candidates[0]
    if modality is not None and modality != detected:
        raise ValidationError(
            f"Modality override '{modality}' conflicts with the stream type "
            f"'{stype}' ('{detected}')."
        )

    info = stream.get("info", {})
    name = str(_first(info.get("name")) or path.stem)
    data = np.asarray(stream.get("time_series"), dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if data.size == 0 or data.shape[0] < 2:
        raise ValidationError(f"Stream '{name}' in {path.name} has no samples.")
    # (n_samples, n_channels) -> (n_channels, n_samples)
    arr = np.ascontiguousarray(data.T)
    n_ch = arr.shape[0]

    timestamps = np.asarray(stream.get("time_stamps", []), dtype=float)
    nominal = _as_float(_first(info.get("nominal_srate")))
    metadata: dict = {
        "stream_name": name,
        "stream_type": stype,
        "n_times": int(arr.shape[1]),
        "xdf_nominal_srate": nominal,
    }
    sampling_rate = None
    if timestamps.size >= 2:
        diffs = np.diff(np.sort(timestamps))
        positive = diffs[diffs > 0]
        if positive.size:
            interval = float(np.median(positive))
            sampling_rate = 1.0 / interval if interval > 0 else None
            if sampling_rate is not None:
                uniform = timestamps[0] + np.arange(timestamps.size) * interval
                jitter = float(np.max(np.abs(np.sort(timestamps) - uniform)))
                metadata["xdf_effective_srate"] = round(sampling_rate, 6)
                metadata["xdf_max_jitter_s"] = round(jitter, 9)
    if sampling_rate is None and nominal:
        sampling_rate = nominal
    elif sampling_rate is not None and nominal:
        drift = abs(sampling_rate - nominal) / nominal
        if drift > 0.01:
            metadata["xdf_rate_drift_pct"] = round(drift * 100, 3)

    channel_names, channel_units = _channel_labels(info, n_ch)
    annotations = _marker_annotations(streams, path.name)
    if annotations:
        metadata["annotations"] = annotations

    return BrainRecording(
        data=arr,
        modality=detected,
        sampling_rate=sampling_rate,
        channel_names=channel_names,
        channel_units=channel_units,
        units=channel_units[0] if channel_units and len(set(channel_units)) == 1 else None,
        source_path=path,
        source_format="xdf",
        metadata=metadata,
    )


def _first(value):
    """XDF info fields are nested lists of one string."""
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _as_float(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def _channel_labels(info: dict, n_ch: int) -> tuple[list[str], list[str]]:
    """Channel labels/units from the stream desc, or positional fallbacks."""
    try:
        desc = info.get("desc") or {}
        if isinstance(desc, (list, tuple)):
            desc = desc[0] if desc else {}
        channels = desc.get("channels") or {}
        if isinstance(channels, (list, tuple)):
            channels = channels[0] if channels else {}
        entries = channels.get("channel") or []
        names, units = [], []
        for entry in entries:
            names.append(str(_first(entry.get("label")) or ""))
            units.append(str(_first(entry.get("unit")) or ""))
        if len(names) == n_ch and all(names):
            return names, units
    except (AttributeError, TypeError, IndexError):
        pass
    return [f"ch{i}" for i in range(n_ch)], []


def _marker_annotations(streams: list, filename: str) -> list[dict]:
    """LSL marker streams (string-valued) -> event annotations."""
    out = []
    for stream in streams:
        info = stream.get("info", {})
        stype = str(_first(info.get("type")) or "").lower()
        if stype not in ("markers", "marker", "events", "event"):
            continue
        series = stream.get("time_series") or []
        stamps = stream.get("time_stamps")
        if stamps is None:
            continue
        try:
            import numpy as np

            t0 = None
            for value, ts in zip(series, np.asarray(stamps, dtype=float).tolist(), strict=False):
                if t0 is None:
                    t0 = float(ts)
                text = value[0] if isinstance(value, (list, tuple)) else value
                out.append(
                    {
                        "onset_s": round(float(ts) - t0, 6),
                        "duration_s": 0.0,
                        "description": str(text),
                    }
                )
                if len(out) >= 10_000:
                    return out
        except Exception:
            return []
    return out
