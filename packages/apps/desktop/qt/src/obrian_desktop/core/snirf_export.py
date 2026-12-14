"""SNIRF derivative export — established fNIRS container format.

Writes a spec-shaped HDF5 ``.snirf`` file (formatVersion 1.0) plus a
``<name>.snirf.json`` provenance sidecar, matching the convention used by
``mne_export``. Only recordings whose channel metadata carries the full
MNE fNIRS probe layout are eligible: channel names of the form
``S<src>_D<det> <wavelength>`` plus 12-float ``channel_positions`` rows
(source xyz | detector xyz | midpoint xyz | wavelength nm). Anything less
is refused rather than written with invented geometry.

Structure written (SNIRF 1.0):

- ``/formatVersion`` = ``"1.0"``
- ``/nirs/MeasurementFrequency`` — sampling rate in Hz
- ``/nirs/data1/dataTimeSeries`` — ``(timepoints, channels)`` float64
- ``/nirs/data1/time`` — sample times in seconds
- ``/nirs/data1/measurementListN`` — per-channel source/detector/
  wavelength indices (1-based, into ``/nirs/probe`` tables)
- ``/nirs/probe`` — ``wavelengths``, ``sourceLabels``/``sourcePos3D``,
  ``detectorLabels``/``detectorPos3D`` reconstructed from channel geometry
- ``/nirs/stimN`` — recording annotations as stimulation markers
- ``/nirs/metaDataTags`` — units, subject id, coord frame
- ``/nirs/instrumentation/manufacturer`` — marks OBrian provenance
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from obrian_desktop.core.outputs import atomic_write_text, remove_outputs
from obrian_desktop.core.provenance import build_provenance

_CHANNEL_RE = re.compile(r"^S(?P<src>\d+)_D(?P<det>\d+)\s+(?P<wave>\d+(?:\.\d+)?)$")


def _parse_channels(
    rec: Any,
) -> (
    tuple[
        list[str],
        list[str],
        list[float],
        dict[str, list[float]],
        dict[str, list[float]],
        list[tuple[int, int, int]],
    ]
    | None
):
    """Parse ``S#_D# λ`` names + positions → probe tables.

    Returns ``(source_labels, detector_labels, wavelengths, src_xyz,
    det_xyz, per_channel_(src_idx, det_idx, wave_idx))`` all indices
    0-based, or ``None`` when the recording cannot populate a valid probe.
    """
    names = rec.channel_names or []
    positions = rec.channel_positions or []
    if not names or len(positions) != len(names):
        return None
    sources: list[str] = []
    detectors: list[str] = []
    wavelengths: list[float] = []
    src_xyz: dict[str, list[float]] = {}
    det_xyz: dict[str, list[float]] = {}
    links: list[tuple[int, int, int]] = []
    for name, pos in zip(names, positions, strict=True):
        m = _CHANNEL_RE.match(str(name).strip())
        if not m or len(pos) < 10:
            return None
        wave_name = float(m.group("wave"))
        wave_pos = float(pos[9])
        if abs(wave_pos - wave_name) > 1.0:
            return None  # name/geometry disagree — do not guess
        src, det = f"S{m.group('src')}", f"D{m.group('det')}"
        if src not in src_xyz:
            sources.append(src)
            src_xyz[src] = [float(pos[0]), float(pos[1]), float(pos[2])]
        if det not in det_xyz:
            detectors.append(det)
            det_xyz[det] = [float(pos[3]), float(pos[4]), float(pos[5])]
        if wave_name not in wavelengths:
            wavelengths.append(wave_name)
        links.append((sources.index(src), detectors.index(det), wavelengths.index(wave_name)))
    return sources, detectors, wavelengths, src_xyz, det_xyz, links


def can_export_snirf(rec: Any) -> bool:
    """True when ``rec`` has the fNIRS probe metadata SNIRF requires."""
    if (rec.modality or "").lower() != "fnirs":
        return False
    types = rec.channel_types or []
    if types and not all(str(t).startswith("fnirs") for t in types):
        return False
    return _parse_channels(rec) is not None


def export_snirf(
    rec: Any,
    out_path: str | Path,
    ops: list[dict[str, Any]] | None = None,
    *,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``rec`` as ``.snirf`` + ``.snirf.json`` provenance sidecar."""
    parsed = _parse_channels(rec)
    if parsed is None or (rec.modality or "").lower() != "fnirs":
        raise ValueError(
            "SNIRF export requires an fNIRS recording with 'S#_D# <wavelength>' "
            "channel names and 12-float channel positions (source/detector/"
            "midpoint geometry + wavelength)."
        )
    import h5py

    sources, detectors, wavelengths, src_xyz, det_xyz, links = parsed

    out = Path(out_path)
    if out.suffix != ".snirf":
        out = out.with_suffix(".snirf")
    sidecar_path = out.with_suffix(".snirf.json")
    pre_existing = out.exists()

    data = np.asarray(rec.data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"SNIRF export expects (channels, time) data, got shape {data.shape}")
    n_ch, n_times = data.shape
    sfreq = float(rec.sampling_rate or 0.0)
    if sfreq <= 0:
        raise ValueError("SNIRF export requires a known sampling rate")

    fd, tmp_name = tempfile.mkstemp(suffix=".snirf", dir=out.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with h5py.File(tmp, "w") as f:
            f.create_dataset("formatVersion", data=np.bytes_("1.0"))
            nirs = f.create_group("nirs")
            nirs.create_dataset("MeasurementFrequency", data=np.float64(sfreq))
            probe = nirs.create_group("probe")
            probe.create_dataset("wavelengths", data=np.asarray(wavelengths, dtype=np.float64))
            probe.create_dataset(
                "sourceLabels", data=np.asarray([s.encode() for s in sources], dtype="S16")
            )
            probe.create_dataset("sourcePos3D", data=np.asarray([src_xyz[s] for s in sources]))
            probe.create_dataset(
                "detectorLabels", data=np.asarray([d.encode() for d in detectors], dtype="S16")
            )
            probe.create_dataset("detectorPos3D", data=np.asarray([det_xyz[d] for d in detectors]))
            data1 = nirs.create_group("data1")
            data1.create_dataset("dataTimeSeries", data=data.T)
            data1.create_dataset("time", data=np.arange(n_times, dtype=np.float64) / sfreq)
            for i, (si, di, wi) in enumerate(links, start=1):
                ml = data1.create_group(f"measurementList{i}")
                ml.create_dataset("dataType", data=np.int32(1))
                ml.create_dataset("dataTypeIndex", data=np.int32(1))
                ml.create_dataset("sourceIndex", data=np.int32(si + 1))
                ml.create_dataset("detectorIndex", data=np.int32(di + 1))
                ml.create_dataset("wavelengthIndex", data=np.int32(wi + 1))
            for i, ann in enumerate((rec.metadata or {}).get("annotations") or [], start=1):
                stim = nirs.create_group(f"stim{i}")
                stim.create_dataset("name", data=np.bytes_(str(ann.get("description", f"stim{i}"))))
                onset = float(ann.get("onset_s") or 0.0)
                dur = float(ann.get("duration_s") or 0.0)
                stim.create_dataset(
                    "data",
                    data=np.asarray([[onset, max(dur, 1e-3), 1.0]], dtype=np.float64),
                )
            tags = nirs.create_group("metaDataTags")
            for key, val in (
                ("TimeUnit", b"s"),
                ("FrequencyUnit", b"Hz"),
                ("LengthUnit", b"m"),
                ("SubjectID", b"obrian-derivative"),
            ):
                tags.create_dataset(key, data=np.asarray([val]))
            tags.create_dataset(
                "MNE_coordFrame",
                data=np.asarray([(rec.metadata or {}).get("coord_frame") or 4], dtype=np.int64),
            )
            nirs.create_group("instrumentation").create_dataset(
                "manufacturer", data=np.bytes_("OBrian")
            )
        os.replace(tmp, out)
    except Exception:
        remove_outputs(tmp)
        if not pre_existing:
            remove_outputs(out)
        raise

    sidecar = {
        "schema": "obrian.derivative/1",
        "format": "snirf",
        "sampling_rate": rec.sampling_rate,
        "modality": rec.modality,
        "channel_names": list(rec.channel_names or []),
        "channel_types": list(rec.channel_types) if rec.channel_types else None,
        "units": rec.units,
        "operations": [o.get("op") for o in (rec.metadata or {}).get("operations", [])],
        "provenance": build_provenance(
            source_path=getattr(rec, "source_path", None),
            output_path=out,
            output_format="snirf+h5-json-sidecar",
            method="obrian-desktop workbench",
            params={"ops": ops or []},
            source_kind=str(getattr(rec, "source_format", "") or rec.modality or ""),
        ),
    }
    if extra:
        sidecar.update({k: v for k, v in extra.items() if v not in (None, "", [])})
    atomic_write_text(sidecar_path, json.dumps(sidecar, indent=2, default=str))
    return out
