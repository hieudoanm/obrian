"""Load recordings from files into BrainRecording objects.

Format loaders never resample, filter or modify the data — they only extract
metadata. Model-specific preprocessing belongs to the adapter/upstream model.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from obrian.core.exceptions import ValidationError
from obrian.data.recording import BrainRecording

_FORMATS = {
    ".npy": "numpy",
    ".npz": "numpy",
    ".fif": "mne",
    ".edf": "mne",
    ".bdf": "mne",
    ".vhdr": "mne",
    ".snirf": "mne",
    ".nir": "mne",
    ".hdr": "mne",
    ".set": "mne",  # EEGLAB
    ".ds": "mne",  # CTF MEG (a directory, not a file)
    ".sqd": "mne",  # KIT/Yokogawa MEG
    ".con": "mne",  # KIT/Yokogawa MEG
    ".mff": "mne",  # EGI/Philips (a directory, like CTF .ds)
    ".lay": "mne",  # Persyst — the .dat companion must sit alongside
    ".gdf": "mne",  # GDF — common in BCI competition archives
    ".cnt": "mne",  # Neuroscan/ANT
    ".xdf": "xdf",  # Lab Streaming Layer
    ".ns1": "neo",  # Blackrock
    ".ns2": "neo",
    ".ns3": "neo",
    ".ns4": "neo",
    ".ns5": "neo",
    ".ns6": "neo",
    ".nev": "neo",
    ".plx": "neo",  # Plexon
    ".ncs": "neo",  # Neuralynx (reads the whole dataset directory)
    ".nwb": "nwb",  # Neurodata Without Borders
}


_FNMIRS_TYPES = {"fnirs_cw_amplitude", "fnirs_od", "hbo", "hbr"}

# Neuroimaging formats we recognise but cannot ingest yet — fail loudly
# instead of silently mis-parsing or treating them as electrophysiology.
_UNSUPPORTED_NEUROIMAGING = {
    ".dscalar.nii": "CIFTI dense scalar (no time dimension)",
    ".dlabel.nii": "CIFTI dense label (a parcellation atlas, not a recording)",
    ".mgz": "FreeSurfer volume",
}

#: Compound extensions checked before plain suffixes.
_COMPOUND_FORMATS = {
    ".gii": "gifti",
    ".nii.gz": "nifti",
    ".dtseries.nii": "cifti",
    ".ptseries.nii": "ptseries",
    ".xdf.gz": "xdf",
}


def load_recording(path: str | Path, modality: str | None = None) -> BrainRecording:
    """Load a recording file. Format is inferred from the extension."""
    path = Path(path)
    suffix = path.name.lower()
    for ext, kind in _UNSUPPORTED_NEUROIMAGING.items():
        if suffix.endswith(ext):
            raise ValidationError(
                f"{kind} input ({path.name}) is not supported. "
                "Supported neuroimaging inputs: NIfTI volumes (.nii/.nii.gz), "
                "CIFTI time series (.dtseries.nii/.ptseries.nii) and GIFTI "
                "surface series (.func.gii); voxel volumes can be "
                "atlas-parcellated via the 'parcellate' extra."
            )
    fmt = None
    for ext, kind in _COMPOUND_FORMATS.items():
        if suffix.endswith(ext):
            fmt = kind
            break
    if fmt is None:
        fmt = _FORMATS.get(path.suffix.lower())
    if fmt is None and path.suffix.lower() == ".nii":
        fmt = "nifti"
    if fmt is None:
        raise ValidationError(
            f"Unsupported file format '{path.suffix}'. Supported: {sorted(set(_FORMATS.values()))}"
        )
    if fmt == "nifti":
        from obrian.data.formats.nifti import load_nifti

        return load_nifti(path, modality)
    if fmt == "cifti":
        from obrian.data.formats.nifti import load_cifti

        return load_cifti(path, modality)
    if fmt == "ptseries":
        from obrian.data.formats.nifti import load_ptseries

        return load_ptseries(path, modality)
    if fmt == "xdf":
        from obrian.data.formats.xdf import load_xdf

        return load_xdf(path, modality)
    if fmt == "neo":
        from obrian.data.formats.neo import load_neo

        return load_neo(path, modality)
    if fmt == "nwb":
        from obrian.data.formats.nwb import load_nwb

        return load_nwb(path, modality)
    if fmt == "gifti":
        from obrian.data.formats.gifti import load_gifti

        return load_gifti(path, modality)
    loader = {"numpy": _load_numpy, "mne": _load_mne}[fmt]
    return loader(path, modality)


def _load_numpy(path: Path, modality: str | None) -> BrainRecording:
    try:
        import numpy as np
    except ImportError as e:
        from obrian.core.release import install_hint

        raise ValidationError(f"Reading .npy files requires NumPy. {install_hint('models')}") from e
    try:
        arr = np.load(path)
    except Exception as e:
        raise ValidationError(f"Cannot read NumPy recording {path.name}: {e}") from e
    if not isinstance(arr, np.ndarray):
        arr = arr[arr.files[0]] if hasattr(arr, "files") else np.asarray(arr)
    if arr.ndim not in (2, 3, 4):
        raise ValidationError(f"NumPy recording must be 2D, 3D or 4D, got {arr.ndim}D")
    n_ch = arr.shape[-2] if arr.ndim >= 3 else arr.shape[0]
    meta = _load_sidecar(path)
    channel_names = meta.get("channel_names") or [f"ch{i}" for i in range(n_ch)]
    if len(channel_names) != n_ch:
        raise ValidationError(
            f"Sidecar channel_names has {len(channel_names)} entries but the "
            f"array has {n_ch} channels."
        )
    channel_units = meta.get("channel_units") or []
    if channel_units and len(channel_units) != n_ch:
        raise ValidationError(
            f"Sidecar channel_units has {len(channel_units)} entries but the "
            f"array has {n_ch} channels."
        )
    return BrainRecording(
        data=arr,
        modality=modality or meta.get("modality") or "eeg",
        sampling_rate=meta.get("sampling_rate"),
        channel_names=channel_names,
        channel_units=channel_units,
        units=meta.get("units"),
        source_path=path,
        source_format="numpy",
        metadata={
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            **({"annotations": meta["annotations"]} if meta.get("annotations") else {}),
        },
    )


def _load_mne(path: Path, modality: str | None) -> BrainRecording:
    try:
        import mne
    except ImportError as e:
        from obrian.core.release import install_hint

        raise ValidationError(
            f"Reading this format requires MNE-Python. {install_hint('models')}"
        ) from e
    # mne.io.read_raw auto-detects fif/edf/bdf/vhdr/snirf/set/ds/sqd/con/etc.
    try:
        raw = mne.io.read_raw(path, preload=False, verbose="ERROR")
    except Exception as e:
        fmt = path.suffix.lstrip(".")
        raise ValidationError(f"Cannot read {path.name} as {fmt} data: {e}") from e
    picks = mne.pick_types(raw.info, meg=True, eeg=True, fnirs=True, seeg=True, ecog=True)
    ch_names = [raw.ch_names[i] for i in picks]
    ch_types = [raw.get_channel_types(picks=[i])[0] for i in picks]
    detected = _guess_modality(ch_types)
    if modality is not None and modality != detected:
        raise ValidationError(
            f"Modality override '{modality}' conflicts with the recording, "
            f"which looks like '{detected}' (channel types: "
            f"{sorted(set(ch_types))}). Pass modality='{detected}' or fix "
            "the file."
        )
    meg_kinds = {}
    for t in ch_types:
        if t in ("mag", "grad", "planar1", "planar2"):
            meg_kinds[t] = meg_kinds.get(t, 0) + 1
    ch_units = _pick_channel_units(ch_types)
    # ``chs[].loc`` carries per-channel geometry: EEG/fNIRS electrode or
    # optode coords; MEG coil position+orientation (12 floats: r0, ex, ey, ez).
    ch_positions = []
    for i in picks:
        loc = raw.info["chs"][i].get("loc")
        ch_positions.append([float(v) for v in loc] if loc is not None else [])
    # coordinate frame of the positions (head/device/ctf) — honest metadata
    coord_frames = {str(raw.info["chs"][i].get("coord_frame", "unknown")) for i in picks}
    metadata = {
        "n_times": raw.n_times,
        "duration_s": raw.times[-1] if raw.n_times else 0.0,
        **({"meg_sensor_kinds": meg_kinds} if meg_kinds else {}),
    }
    if len(coord_frames) == 1:
        metadata["coord_frame"] = next(iter(coord_frames))
    elif len(coord_frames) > 1:
        metadata["coord_frames"] = sorted(coord_frames)
    dev_head_t = raw.info.get("dev_head_t")
    if dev_head_t is not None:
        try:
            import numpy as np

            metadata["dev_head_t"] = np.asarray(dev_head_t).round(6).tolist()
        except Exception:
            pass
    annotations = _annotations(raw)
    if annotations:
        metadata["annotations"] = annotations
    return BrainRecording(
        data=path,  # upstream processor reads the path itself
        modality=detected,
        sampling_rate=raw.info["sfreq"],
        channel_names=ch_names,
        channel_types=ch_types,
        channel_units=ch_units,
        channel_positions=ch_positions,
        units=_pick_units(ch_units),
        source_path=path,
        source_format=path.suffix.lstrip(".").lower(),
        metadata=metadata,
    )


def _annotations(raw: Any) -> list[dict[str, Any]]:
    """MNE annotations → plain dicts (onset/duration in seconds)."""
    try:
        ann = raw.annotations
        if ann is None or len(ann) == 0:
            return []
        return [
            {
                "onset_s": float(onset),
                "duration_s": float(dur),
                "description": str(desc),
            }
            for onset, dur, desc in zip(
                ann.onset.tolist(), ann.duration.tolist(), ann.description.tolist(), strict=True
            )
        ][:10_000]
    except Exception:
        return []


def _guess_modality(ch_types: list[str]) -> str:
    # fNIRS channel types in MNE: fnirs_cw_amplitude, fnirs_od, hbo, hbr.
    # Match explicitly — an arbitrary channel *name* must not imply fNIRS.
    if any(t in _FNMIRS_TYPES for t in ch_types):
        return "fnirs"
    if any(t in ("seeg", "ecog", "dbs") for t in ch_types):
        return "ieeg"
    if any(t in ("mag", "grad", "planar1", "planar2") for t in ch_types):
        return "meg"
    return "eeg"


# Physical unit per MNE channel type, following MNE's FIFF unit codes:
#   eeg/seeg/ecog/dbs -> FIFF_UNIT_V ("V")
#   mag -> FIFF_UNIT_T ("T"); grad/planar -> FIFF_UNIT_T_M ("T/m")
#   hbo/hbr -> FIFF_UNIT_MOL ("M", haemoglobin concentration)
#   fnirs_od -> FIFF_UNIT_NONE (dimensionless optical density, labelled "OD")
#   fnirs_cw_amplitude -> FIFF_UNIT_V ("V", raw photodetector voltage)
# Optical density, concentration and raw amplitude are different quantities
# and must never share one reported unit.
_CHANNEL_UNIT = {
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


def _pick_channel_units(ch_types: list[str]) -> list[str]:
    """Per-channel units aligned with the picked channel list.

    Unknown channel types get "unknown" — never a guessed unit.
    """
    return [_CHANNEL_UNIT.get(t, "unknown") for t in ch_types]


def _pick_units(ch_units: list[str]) -> str | None:
    """Scalar unit summary: the common unit, or None for mixed/unknown."""
    known = {u for u in ch_units if u and u != "unknown"}
    if len(known) != 1 or len(known) != len({u for u in ch_units if u}):
        return None  # mixed units or any unknown -> no scalar claim
    return known.pop()


def _load_sidecar(path: Path) -> dict:
    """Read ``<file>.json`` metadata sidecar for NumPy recordings.

    Supported keys: sampling_rate (Hz, positive finite), modality, units,
    channel_names, channel_units — all optional, all type-checked.
    """
    import json

    sidecar = path.with_suffix(path.suffix + ".json")
    if not sidecar.is_file():
        return {}
    try:
        meta = json.loads(sidecar.read_text())
    except json.JSONDecodeError as e:
        raise ValidationError(f"Invalid JSON in sidecar {sidecar.name}: {e}") from e
    if not isinstance(meta, dict):
        raise ValidationError(f"Sidecar {sidecar.name} must contain a JSON object.")
    if "sampling_rate" in meta:
        sr = meta["sampling_rate"]
        if (
            not isinstance(sr, (int, float))
            or isinstance(sr, bool)
            or not math.isfinite(sr)
            or sr <= 0
        ):
            raise ValidationError(
                f"Sidecar {sidecar.name}: sampling_rate must be a positive "
                f"finite number, got {sr!r}."
            )
        meta["sampling_rate"] = float(sr)
    for key in ("modality", "units"):
        if key in meta and not isinstance(meta[key], str):
            raise ValidationError(f"Sidecar {sidecar.name}: '{key}' must be a string.")
    for key in ("channel_names", "channel_units"):
        if key in meta and (
            not isinstance(meta[key], list) or not all(isinstance(x, str) for x in meta[key])
        ):
            raise ValidationError(f"Sidecar {sidecar.name}: '{key}' must be a list of strings.")
    return meta


def validate_recording(rec: BrainRecording) -> None:
    """Basic sanity checks every adapter can rely on."""
    if rec.sampling_rate is not None and (
        not math.isfinite(rec.sampling_rate) or rec.sampling_rate <= 0
    ):
        raise ValidationError(f"Invalid sampling rate: {rec.sampling_rate}")
    if rec.data is None:
        raise ValidationError("Recording has no data")
