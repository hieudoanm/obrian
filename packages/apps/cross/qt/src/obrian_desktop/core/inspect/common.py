"""Shared constants and helpers for recording inspection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: Suffixes the OBrian SDK can load (obrian.data.formats._FORMATS).
SUPPORTED_SUFFIXES = {
    ".npy",
    ".npz",
    ".fif",
    ".edf",
    ".bdf",
    ".vhdr",
    ".snirf",
    ".nir",
    ".hdr",
    ".set",
    ".ds",
    ".sqd",
    ".con",
    ".cnt",
    ".mff",
    ".lay",
    ".gdf",
    ".xdf",
    ".nwb",
    ".ns1",
    ".ns2",
    ".ns3",
    ".ns4",
    ".ns5",
    ".ns6",
    ".nev",
    ".plx",
    ".ncs",
}

MNE_SUFFIXES = SUPPORTED_SUFFIXES - {
    ".npy",
    ".npz",
    ".xdf",
    ".nwb",
    ".ns1",
    ".ns2",
    ".ns3",
    ".ns4",
    ".ns5",
    ".ns6",
    ".nev",
    ".plx",
    ".ncs",
}

#: Formats the SDK loads in memory (not MNE-backed) — windowed reads go
#: through the SDK loader and slice the resulting array.
SDK_MEMORY_SUFFIXES = {
    ".xdf",
    ".nwb",
    ".ns1",
    ".ns2",
    ".ns3",
    ".ns4",
    ".ns5",
    ".ns6",
    ".nev",
    ".plx",
    ".ncs",
}

#: Neuroimaging formats we recognise but cannot ingest — same list the SDK
#: rejects in ``load_recording``; mirrored so the UI can explain *why*.
# NIfTI volumes (.nii/.nii.gz) and CIFTI dense time series (.dtseries.nii)
# ARE supported by the obrian ingestion layer (nifti extra).
_UNSUPPORTED_NEUROIMAGING = {
    ".dscalar.nii": "CIFTI dense scalar",
    ".dlabel.nii": "CIFTI dense label",
    ".surf.gii": "GIFTI surface geometry",
    ".label.gii": "GIFTI label atlas",
    ".mgz": "FreeSurfer volume",
}

# Mirrors obrian.data.formats._CHANNEL_UNIT / _FNMIRS_TYPES / _guess_modality.
FNMIRS_TYPES = {"fnirs_cw_amplitude", "fnirs_od", "hbo", "hbr"}
CHANNEL_UNIT = {
    "eeg": "V",
    "seeg": "V",
    "ecog": "V",
    "dbs": "V",
    "mag": "T",
    "grad": "T/m",
    "planar1": "T/m",
    "planar2": "T/m",
    "hbo": "M",
    "hbr": "M",
    "fnirs_od": "OD",
    "fnirs_cw_amplitude": "V",
}


def guess_modality(ch_types: list[str]) -> str:
    if any(t in FNMIRS_TYPES for t in ch_types):
        return "fnirs"
    if any(t in ("seeg", "ecog", "dbs") for t in ch_types):
        return "ieeg"
    if any(t in ("mag", "grad", "planar1", "planar2") for t in ch_types):
        return "meg"
    return "eeg"


def empty(path: Path, **kw: Any) -> dict[str, Any]:
    out = {
        "ok": False,
        "error": None,
        "path": str(path),
        "file_size": None,
        "format": path.suffix.lstrip(".").lower() or "file",
        "modality": "unknown",
        "sfreq": None,
        "n_channels": None,
        "n_samples": None,
        "duration_s": None,
        "units": None,
        "channel_names": [],
        "channel_types": [],
        "channel_units": [],
        "bad_channels": [],
        "has_positions": False,
        "channel_positions": [],
        "n_events": 0,
        "subject": None,
        "session": None,
        "task": None,
        "shape": None,
        "dtype": None,
    }
    out.update(kw)
    try:
        out["file_size"] = path.stat().st_size
    except OSError:
        pass
    return out


def unsupported_reason(path: Path) -> str | None:
    name = path.name.lower()
    for ext, kind in _UNSUPPORTED_NEUROIMAGING.items():
        if name.endswith(ext):
            return (
                f"{kind} input is not supported. Supported neuroimaging "
                "inputs: NIfTI volumes (.nii/.nii.gz), CIFTI dense and "
                "parcellated series (.dtseries.nii/.ptseries.nii) and "
                "GIFTI surface series (.func.gii); voxel volumes can be "
                "atlas-parcellated into ROI series."
            )
    return None


def sidecar(path: Path) -> dict[str, Any]:
    """Read the ``<file>.json`` sidecar OBrian uses for NumPy recordings.

    Also picks up optional descriptive keys (subject/session/task/events)
    that the SDK ignores but the Explorer can display.
    """
    sidecar = path.with_suffix(path.suffix + ".json")
    if not sidecar.is_file():
        return {}
    try:
        meta = json.loads(sidecar.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    return meta if isinstance(meta, dict) else {}


def str_or_none(v: Any) -> str | None:
    return str(v) if v is not None and str(v) else None
