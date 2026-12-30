"""NWB (Neurodata Without Borders) ingestion.

NWB files carry acquisition data in ElectricalSeries containers. The loader
requires exactly one ElectricalSeries in acquisition — never silently picking
or merging — flattens it in memory, and reports irregular-timestamp series
honestly instead of pretending a uniform rate. Channel labels come from the
electrodes table when present.
"""

from __future__ import annotations

from pathlib import Path

from obrian.core.exceptions import ValidationError
from obrian.data.recording import BrainRecording


def load_nwb(path: Path, modality: str | None) -> BrainRecording:
    try:
        import numpy as np
    except ImportError as e:  # pragma: no cover
        raise ValidationError("Reading NWB files requires NumPy.") from e
    try:
        from pynwb import NWBHDF5IO
    except ImportError as e:
        from obrian.core.release import install_hint

        raise ValidationError(f"Reading NWB files requires pynwb. {install_hint('nwb')}") from e
    try:
        with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
            nwb = io.read()
            series = _find_electrical_series(nwb, path.name)
            return _build_recording(series, path, modality, np, nwb=nwb)
    except ValidationError:
        raise
    except Exception as e:
        raise ValidationError(f"Cannot read {path.name} as NWB data: {e}") from e


def _find_electrical_series(nwb, filename: str):
    from pynwb.ecephys import ElectricalSeries

    found = []
    for name, obj in (nwb.acquisition or {}).items():
        if isinstance(obj, ElectricalSeries):
            found.append((name, obj))
    if not found:
        kinds = [type(o).__name__ for o in (nwb.acquisition or {}).values()]
        raise ValidationError(
            f"{filename} has no ElectricalSeries in acquisition "
            f"(containers found: {kinds or 'none'}). Non-extracellular NWB "
            "data is outside ingestion."
        )
    if len(found) > 1:
        names = [n for n, _ in found]
        raise ValidationError(
            f"{filename} carries multiple ElectricalSeries: {names}. "
            "Ingestion never merges series — export the one you want first."
        )
    return found[0][1]


def _build_recording(series, path: Path, modality: str | None, np, nwb=None) -> BrainRecording:
    data = np.asarray(series.data[:], dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if data.shape[0] < 2:
        raise ValidationError(f"{path.name} has no samples.")
    # NWB stores (time, channels) -> transpose to (channels, samples)
    arr = np.ascontiguousarray(data.T)
    n_ch = arr.shape[0]

    conversion = float(getattr(series, "conversion", 1.0) or 1.0)
    if conversion != 1.0:
        arr = arr * conversion

    sampling_rate = None
    metadata: dict = {
        "nwb_series_name": str(series.name),
        "n_times": int(arr.shape[1]),
        "nwb_native_unit": str(getattr(series, "unit", "") or ""),
    }
    if nwb is not None:
        # file-level context — free to read, no extra IO. Only honest
        # non-empty values land in metadata; absent fields stay absent.
        file_fields = {
            "nwb_session_description": getattr(nwb, "session_description", None),
            "nwb_session_start_time": str(getattr(nwb, "session_start_time", "") or ""),
            "nwb_institution": getattr(nwb, "institution", None),
            "nwb_lab": getattr(nwb, "lab", None),
            "nwb_experimenter": (
                ", ".join(nwb.experimenter) if getattr(nwb, "experimenter", None) else None
            ),
            "nwb_session_id": getattr(nwb, "session_id", None),
        }
        subject = getattr(nwb, "subject", None)
        if subject is not None:
            file_fields["nwb_subject_id"] = getattr(subject, "subject_id", None)
            file_fields["nwb_species"] = getattr(subject, "species", None)
            file_fields["nwb_sex"] = getattr(subject, "sex", None)
            file_fields["nwb_age"] = str(getattr(subject, "age", "") or "")
        for key, value in file_fields.items():
            if value:
                metadata[key] = value
        try:
            if nwb.electrodes is not None:
                metadata["nwb_n_electrodes"] = int(len(nwb.electrodes))
        except Exception:
            pass  # electrode tables are optional in NWB — absent stays absent
    rate = getattr(series, "rate", None)
    if rate is not None and float(rate) > 0:
        sampling_rate = float(rate)
    else:
        timestamps = getattr(series, "timestamps", None)
        if timestamps is not None:
            ts = np.asarray(timestamps[:], dtype=float)
            if ts.size >= 2:
                diffs = np.diff(ts)
                positive = diffs[diffs > 0]
                if positive.size:
                    interval = float(np.median(positive))
                    if interval > 0:
                        sampling_rate = 1.0 / interval
                        uniform = ts[0] + np.arange(ts.size) * interval
                        metadata["nwb_max_jitter_s"] = round(float(np.max(np.abs(ts - uniform))), 9)

    ch_names = _electrode_labels(series, n_ch)
    units = str(getattr(series, "unit", "") or "unknown")

    return BrainRecording(
        data=arr,
        modality=modality or "ieeg",
        sampling_rate=sampling_rate,
        channel_names=ch_names,
        channel_units=[units] * n_ch,
        units=units if units != "unknown" else None,
        source_path=path,
        source_format="nwb",
        metadata=metadata,
    )


def _electrode_labels(series, n_ch: int) -> list[str]:
    """Channel labels from the electrodes table the series references."""
    try:
        table = series.electrodes.table
        rows = series.electrodes.data  # row indices into the table
        labels = []
        for row in rows[:n_ch]:
            label = None
            for col in ("label", "location", "group_name"):
                if col in table.colnames:
                    label = str(table[col][int(row)])
                    if col == "label":
                        break
            labels.append(label or f"ch{len(labels)}")
        if len(labels) == n_ch and any(lab != f"ch{i}" for i, lab in enumerate(labels)):
            return labels
    except Exception:
        pass
    return [f"ch{i}" for i in range(n_ch)]
