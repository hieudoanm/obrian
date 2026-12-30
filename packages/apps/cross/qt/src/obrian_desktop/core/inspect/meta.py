"""Metadata-only file inspection — never materialises signal data."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from obrian_desktop.core.inspect.common import (
    CHANNEL_UNIT,
    MNE_SUFFIXES,
    SDK_MEMORY_SUFFIXES,
    SUPPORTED_SUFFIXES,
    empty,
    guess_modality,
    sidecar,
    str_or_none,
    unsupported_reason,
)


def inspect_file(path: str | Path) -> dict[str, Any]:
    """Metadata-only inspection. Never reads signal data into memory."""
    p = Path(path).expanduser()
    reason = unsupported_reason(p)
    if reason:
        return empty(p, error=reason)
    if not p.is_file() and not (p.is_dir() and p.name.lower().endswith((".ds", ".mff"))):
        return empty(p, error=f"File not found: {p}")
    suffix = p.suffix.lower()
    name = p.name.lower()
    if suffix in (".npy", ".npz"):
        return _inspect_numpy(p)
    if suffix in SDK_MEMORY_SUFFIXES:
        return _inspect_sdk(p)
    if suffix in MNE_SUFFIXES:
        return _inspect_mne(p)
    if suffix == ".nii" or name.endswith((".nii.gz", ".dtseries.nii", ".ptseries.nii")):
        return _inspect_nifti(p)
    if suffix == ".gii":
        return _inspect_gifti(p)
    supported = ", ".join(sorted(s.lstrip(".") for s in SUPPORTED_SUFFIXES))
    return empty(
        p,
        error=(
            f"Unsupported format '{p.suffix or '(none)'}'. "
            f"Supported: {supported}, plus neuroimaging .nii/.nii.gz/"
            ".dtseries.nii. GIFTI/FreeSurfer/CIFTI-scalar are not ingestible."
        ),
    )


def _inspect_nifti(path: Path) -> dict[str, Any]:
    """Metadata-only NIfTI/CIFTI inspection via nibabel's lazy header read."""
    try:
        import nibabel as nib
    except ImportError:
        return empty(path, error="Reading NIfTI/CIFTI files requires nibabel.")
    is_dtseries = path.name.lower().endswith(".dtseries.nii")
    is_ptseries = path.name.lower().endswith(".ptseries.nii")
    is_cifti = is_dtseries or is_ptseries
    if is_ptseries:
        kind = "CIFTI parcellated series"
    elif is_dtseries:
        kind = "CIFTI dense series"
    else:
        kind = "NIfTI volume"
    try:
        img = nib.load(str(path))
    except Exception as e:
        return empty(path, error=f"Cannot read {kind}: {e}")
    shape = [int(s) for s in img.shape]
    try:
        zooms = [float(z) for z in img.header.get_zooms()]
    except Exception:
        zooms = []
    tr = zooms[3] if len(zooms) > 3 and zooms[3] > 0 else None
    if is_cifti:
        try:
            step_ms = float(img.header.get_axis(0).step)
            tr = step_ms / 1000.0 if step_ms > 0 else tr
        except Exception:
            pass
    n_vol = shape[3] if len(shape) > 3 else 1
    duration = (n_vol * tr) if tr else None
    return empty(
        path,
        ok=True,
        modality="fmri",
        sfreq=(1.0 / tr) if tr else None,
        n_channels=int(math.prod(shape[:3])) if len(shape) >= 3 else None,
        n_samples=n_vol,
        duration_s=duration,
        shape=shape,
        dtype=str(img.get_data_dtype()),
    )


def _inspect_numpy(path: Path) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError:
        return empty(path, error="Reading .npy files requires NumPy.")
    try:
        if path.suffix.lower() == ".npz":
            from obrian_desktop.core.npz import AmbiguousArrayError, select_array

            try:
                arr = select_array(path)
            except AmbiguousArrayError as e:
                return empty(path, error=str(e))
        else:
            arr = np.load(path, mmap_mode="r")
    except Exception as e:
        return empty(path, error=f"Cannot read NumPy recording: {e}")
    if arr.ndim not in (2, 3, 4):
        return empty(path, error=f"NumPy recording must be 2-D, 3-D or 4-D, got {arr.ndim}-D.")
    shape = [int(s) for s in arr.shape]
    n_ch = shape[-2] if arr.ndim >= 2 else shape[0]
    n_samples = shape[-1]
    meta = sidecar(path)
    arrays = None
    if path.suffix.lower() == ".npz":
        from obrian_desktop.core.npz import array_meta

        inv = array_meta(path).get("arrays")
        if inv and len(inv) > 1:
            arrays = inv
    names = list(meta.get("channel_names") or [])
    types = list(meta.get("channel_types") or [])
    units = list(meta.get("channel_units") or [])
    positions = meta.get("channel_positions") or []
    xyz = [
        [float(p[0]), float(p[1]), float(p[2])]
        for p in positions
        if isinstance(p, (list, tuple)) and len(p) >= 3
    ]
    events = meta.get("events") or meta.get("annotations") or []
    sfreq = meta.get("sampling_rate")
    duration = (n_samples / sfreq) if isinstance(sfreq, (int, float)) and sfreq > 0 else None
    modality = meta.get("modality") or "unknown"
    return empty(
        path,
        ok=True,
        modality=modality if isinstance(modality, str) else "unknown",
        sfreq=float(sfreq) if isinstance(sfreq, (int, float)) else None,
        n_channels=n_ch,
        n_samples=n_samples,
        duration_s=duration,
        units=meta.get("units") if isinstance(meta.get("units"), str) else None,
        channel_names=names[:n_ch],
        channel_types=types[:n_ch],
        channel_units=units[:n_ch],
        has_positions=bool(positions),
        channel_positions=xyz[:n_ch],
        bad_channels=[str(b) for b in (meta.get("bad_channels") or [])],
        n_events=len(events) if isinstance(events, list) else 0,
        subject=str_or_none(meta.get("subject")),
        session=str_or_none(meta.get("session")),
        task=str_or_none(meta.get("task")),
        shape=shape,
        dtype=str(arr.dtype),
        arrays=arrays,
    )


def _inspect_mne(path: Path) -> dict[str, Any]:
    try:
        import mne
        import numpy as np
    except ImportError:
        return empty(
            path,
            error="Reading this format requires MNE-Python (install the 'models' extra).",
        )
    try:
        raw = mne.io.read_raw(path, preload=False, verbose="ERROR")
    except Exception as e:
        return empty(path, error=f"Cannot read recording: {type(e).__name__}: {e}")
    try:
        picks = mne.pick_types(raw.info, meg=True, eeg=True, fnirs=True, seeg=True, ecog=True)
        ch_names = [raw.ch_names[i] for i in picks]
        ch_types = [raw.get_channel_types(picks=[i])[0] for i in picks]
        ch_units = [CHANNEL_UNIT.get(t, "unknown") for t in ch_types]
        bads = list(raw.info["bads"] or [])
        has_pos = False
        ch_pos: list[list[float]] = []
        for i in picks:
            loc = raw.info["chs"][i].get("loc")
            try:
                xyz = [float(loc[0]), float(loc[1]), float(loc[2])]
            except (TypeError, ValueError, IndexError):
                xyz = [0.0, 0.0, 0.0]
            if loc is not None and np.abs(np.asarray(loc[:3], dtype=float)).sum() > 0:
                has_pos = True
            ch_pos.append(xyz)
        n_times = int(raw.n_times)
        sfreq = float(raw.info["sfreq"])
        duration = float(raw.times[-1]) if n_times else 0.0
        n_events = len(raw.annotations) if raw.annotations is not None else 0
        subj = raw.info.get("subject_info") or {}
        subject = subj.get("his_id") if isinstance(subj, dict) else None
        known = {u for u in ch_units if u != "unknown"}
        units = known.pop() if len(known) == 1 else None
        return empty(
            path,
            ok=True,
            modality=guess_modality(ch_types),
            sfreq=sfreq,
            n_channels=len(ch_names),
            n_samples=n_times,
            duration_s=duration,
            units=units,
            channel_names=ch_names,
            channel_types=ch_types,
            channel_units=ch_units,
            bad_channels=[b for b in bads if b in ch_names],
            has_positions=has_pos,
            channel_positions=ch_pos,
            n_events=n_events,
            subject=str_or_none(subject),
            shape=[len(ch_names), n_times],
            dtype=None,
        )
    finally:
        raw.close()


def _inspect_sdk(path: Path) -> dict[str, Any]:
    """Inspection for in-memory SDK formats (xdf/neo/nwb).

    Unlike the MNE/nibabel paths these loaders materialise the signal —
    the memory cost of one load is accepted because the formats have no
    metadata-only reader.
    """
    try:
        from obrian.data.formats import load_recording
    except ImportError:
        return empty(path, error="Recording inspection requires the obrian SDK.")
    try:
        rec = load_recording(path)
    except Exception as e:
        return empty(path, error=str(e))
    import numpy as np

    arr = np.asarray(rec.data)
    n_ch, n_times = arr.shape[0], arr.shape[-1]
    duration = None
    if rec.sampling_rate:
        duration = n_times / rec.sampling_rate
    # format-specific metadata (nwb_*, xdf effective rate/jitter, neo units)
    # rides into the detail view — the Inspection section renders it verbatim
    details = {
        k: v
        for k, v in (rec.metadata or {}).items()
        if isinstance(v, (str, int, float, bool)) and k != "annotations"
    }
    return empty(
        path,
        ok=True,
        modality=rec.modality,
        sfreq=rec.sampling_rate,
        n_channels=int(n_ch),
        n_samples=int(n_times),
        duration_s=duration,
        units=rec.units,
        channel_names=list(rec.channel_names or []),
        channel_units=list(rec.channel_units or []),
        n_events=len((rec.metadata or {}).get("annotations", [])),
        subject=details.get("nwb_subject_id"),
        session=details.get("nwb_session_id"),
        shape=[int(s) for s in arr.shape],
        **details,
    )


def _inspect_gifti(path: Path) -> dict[str, Any]:
    """Metadata-only GIFTI inspection — surface geometry/labels fail loudly."""
    try:
        import nibabel as nib
    except ImportError:
        return empty(path, error="Reading GIFTI files requires nibabel.")
    try:
        img = nib.load(str(path))
    except Exception as e:
        return empty(path, error=f"Cannot read GIFTI: {e}")
    intents = {int(a.intent) for a in img.darrays}
    if intents & {1008, 1009}:
        return empty(
            path,
            error=(
                "Surface geometry file (mesh coordinates/triangles) — "
                "not a recording. Surface data series (.func.gii) are supported."
            ),
        )
    if intents == {1002}:
        return empty(path, error="GIFTI label file (a parcellation atlas), not a recording.")
    data_arrays = [a for a in img.darrays if int(a.intent) not in {1002, 1008, 1009}]
    n_frames = len(data_arrays)
    n_vertices = int(data_arrays[0].data.reshape(-1).shape[0]) if data_arrays else None
    if n_frames < 2:
        return empty(path, error="Single spatial map, not a time series.")
    dtypes = sorted({str(a.datatype) for a in data_arrays})
    return empty(
        path,
        ok=True,
        modality="fmri",
        n_channels=n_vertices,
        n_samples=n_frames,
        sfreq=None,
        shape=[n_vertices, n_frames],
        dtype=dtypes[0] if len(dtypes) == 1 else ",".join(dtypes),
        gifti_intents=sorted(intents),
        gifti_frames=n_frames,
        gifti_vertices=n_vertices,
    )
