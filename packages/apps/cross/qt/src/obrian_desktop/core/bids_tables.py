"""BIDS sidecar writers — channels/events/electrodes TSV, EDF data, JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from obrian_desktop.core.outputs import atomic_write_text

_CHANNEL_TYPE_MAP = {
    "ref_meg": "ref_meg",
    "stim": "stim",
    "eog": "eog",
    "ecg": "ecg",
    "emg": "emg",
    "eeg": "eeg",
    "seeg": "seeg",
    "ecog": "ecog",
    "dbs": "dbs",
    "misc": "misc",
    "fnirs_cw_amplitude": "misc",
    "fnirs_od": "misc",
    "fnirs_concentration": "hbo",
}

_BIDS_TYPES = {
    "eeg",
    "seeg",
    "ecog",
    "meg",
    "ref_meg",
    "stim",
    "eog",
    "ecg",
    "emg",
    "dbs",
    "misc",
    "bio",
    "sys",
    "hbo",
    "hbr",
    "hbt",
}


def bids_channel_type(rec_type: str | None, datatype: str) -> str:
    t = (rec_type or "").lower()
    if t in _CHANNEL_TYPE_MAP:
        return _CHANNEL_TYPE_MAP[t]
    if datatype == "meg" and t in ("mag", "grad", "planar1", "planar2"):
        return "meg"
    if t.startswith("fnirs"):
        return "misc"
    return (
        t
        if t
        in {
            "eeg",
            "seeg",
            "ecog",
            "meg",
            "ref_meg",
            "stim",
            "eog",
            "ecg",
            "emg",
            "dbs",
            "misc",
            "bio",
            "sys",
        }
        else "misc"
    )


def write_channels_tsv(path: Path, rec: Any, datatype: str) -> None:
    names = rec.channel_names or []
    types = rec.channel_types or [None] * len(names)
    units = rec.channel_units or [None] * len(names)
    bad = set((rec.metadata or {}).get("bad_channels") or [])
    positions = rec.channel_positions or []
    lines = [
        "name\ttype\tunits\tstatus\tlow_cutoff\thigh_cutoff\tcoord_system\tloc_x\tloc_y\tloc_z\tgroup"
    ]
    for i, name in enumerate(names):
        pos = positions[i] if i < len(positions) else []
        loc = "\t".join(f"{float(pos[j]):.6f}" for j in range(3)) if len(pos) >= 3 else "\t\t\t"
        ctype = bids_channel_type(types[i] if i < len(types) else None, datatype)
        status = "bad" if name in bad else "good"
        units_v = units[i] if i < len(units) else ""
        lines.append(f"{name}\t{ctype}\t{units_v or ''}\t{status}\t\t\t\t{loc}\t")
    atomic_write_text(path, "\n".join(lines) + "\n")


def write_events_tsv(path: Path, rec: Any) -> int:
    anns = (rec.metadata or {}).get("annotations") or []
    lines = ["onset\tduration\ttrial_type\tvalue\tstim_channel"]
    for ann in anns:
        onset = float(ann.get("onset_s") or 0.0)
        dur = float(ann.get("duration_s") or 0.0)
        trial = str(ann.get("description") or "event").replace("\t", " ").replace("\n", " ")
        lines.append(f"{onset:.6f}\t{max(dur, 0.0):.6f}\t{trial}\t\tEDF Annotations")
    atomic_write_text(path, "\n".join(lines) + "\n")
    return len(anns)


def write_edf(rec: Any, path: Path) -> None:
    """Write the recording as EDF+ via MNE (BIDS-EEG/iEEG compatible)."""
    import mne

    data = np.asarray(rec.data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"BIDS EDF export expects (channels, time), got {data.shape}")
    ch_types = rec.channel_types or ["eeg"] * data.shape[0]
    type_map = {
        "seeg": "seeg",
        "ecog": "ecog",
        "eeg": "eeg",
        "eog": "eog",
        "ecg": "ecg",
        "emg": "emg",
        "misc": "misc",
        "stim": "stim",
        "dbs": "seeg",
    }
    info = mne.create_info(
        [str(n) for n in (rec.channel_names or [f"CH{i}" for i in range(data.shape[0])])],
        float(rec.sampling_rate),
        [type_map.get(str(t).lower(), "eeg") for t in ch_types],
    )
    if (rec.metadata or {}).get("bad_channels"):
        info["bads"] = [str(b) for b in rec.metadata["bad_channels"]]
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    anns = (rec.metadata or {}).get("annotations") or []
    if anns:
        onsets = np.array([float(a.get("onset_s") or 0.0) for a in anns])
        durs = np.array([max(float(a.get("duration_s") or 0.0), 1e-3) for a in anns])
        descs = [str(a.get("description") or "event") for a in anns]
        raw.set_annotations(mne.Annotations(onsets, durs, descs))
    raw.export(path, fmt="edf", overwrite=True, verbose="ERROR")


def write_dataset_description(root: Path, rec: Any, datatype: str) -> None:
    import obrian

    atomic_write_text(
        root / "dataset_description.json",
        json.dumps(
            {
                "Name": f"OBrian {datatype} derivative",
                "BIDSVersion": "1.8.0",
                "DatasetType": "derivative",
                "GeneratedBy": [
                    {"Name": "OBrian Desktop", "Version": getattr(obrian, "__version__", "unknown")}
                ],
            },
            indent=2,
        ),
    )


def write_electrodes(path: Path, rec: Any) -> None:
    names = rec.channel_names or []
    positions = rec.channel_positions or []
    lines = ["name\tx\ty\tz"]
    for i, name in enumerate(names):
        pos = positions[i] if i < len(positions) else []
        if len(pos) >= 3:
            lines.append(f"{name}\t{float(pos[0]):.6f}\t{float(pos[1]):.6f}\t{float(pos[2]):.6f}")
    atomic_write_text(path, "\n".join(lines) + "\n")
