"""NIfTI and CIFTI ingestion for fMRI recordings.

Loaders never resample, parcellate or modify the data — they extract the
array plus the spatial metadata (affine, TR) adapters and the parcellation
engine need. Heavy deps (nibabel) are imported lazily so the base install
stays light.

Supported:
  * ``.nii`` / ``.nii.gz`` — 3-D or 4-D volumes. 4-D becomes a voxel-time
    recording ``(X, Y, Z, T)`` with the voxel affine and TR preserved in
    metadata; 3-D single volumes load as ``(X, Y, Z, 1)``.
  * ``.dtseries.nii`` — CIFTI-2 dense time series. The data matrix
    ``(T, n_grayordinates)`` is transposed to ``(n_grayordinates, T)`` and the
    brain-structure breakdown (cortex left/right + subcortical voxels, per
    the CIFTI brain-model axis) is recorded in metadata.
  * ``.ptseries.nii`` — CIFTI-2 parcellated time series. The data matrix
    ``(T, n_parcels)`` is transposed to ``(n_parcels, T)`` with the parcel
    names as channel names — the direct input format for ROI-series models
    (BrainLM/CortexMAE families) when the parcellation matches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from obrian.core.exceptions import ValidationError
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording


def _require_nibabel():
    try:
        import nibabel as nib
    except ImportError as e:
        raise ValidationError(
            f"Reading NIfTI/CIFTI files requires nibabel. {install_hint('nifti')}"
        ) from e
    return nib


def load_nifti(path: Path, modality: str | None) -> BrainRecording:
    """Load a 3-D/4-D NIfTI volume as a voxel-space fMRI recording."""
    nib = _require_nibabel()
    modality = modality or "fmri"
    if modality != "fmri":
        raise ValidationError(f"NIfTI volumes are fmri recordings, got modality '{modality}'.")
    try:
        img = nib.load(str(path))
    except Exception as e:
        raise ValidationError(f"Cannot read NIfTI file {path.name}: {e}") from e
    if img.ndim not in (3, 4):
        raise ValidationError(f"NIfTI recording must be 3-D or 4-D, got {img.ndim}-D")
    arr = np.asanyarray(img.dataobj, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., None]
    zooms = img.header.get_zooms()
    tr = float(zooms[3]) if len(zooms) > 3 and zooms[3] > 0 else None
    metadata: dict[str, Any] = {
        "space": "voxel",
        "affine": np.asarray(img.affine, dtype=np.float64).tolist(),
        "spatial_shape": list(arr.shape[:3]),
        "n_frames": int(arr.shape[3]),
    }
    if tr is not None:
        metadata["tr_seconds"] = tr
    return BrainRecording(
        data=arr,
        modality="fmri",
        sampling_rate=(1.0 / tr) if tr else None,
        channel_names=[],
        source_path=Path(path),
        source_format="nifti",
        units="bold",
        metadata=metadata,
    )


def load_cifti(path: Path, modality: str | None) -> BrainRecording:
    """Load a CIFTI-2 dense time series as a grayordinate-series recording."""
    nib = _require_nibabel()
    modality = modality or "fmri"
    if modality != "fmri":
        raise ValidationError(f"CIFTI files are fmri recordings, got modality '{modality}'.")
    try:
        img = nib.load(str(path))
    except Exception as e:
        raise ValidationError(f"Cannot read CIFTI file {path.name}: {e}") from e
    if not isinstance(img, nib.Cifti2Image):
        raise ValidationError(f"{path.name} is not a CIFTI-2 image.")
    matrix = np.asanyarray(img.dataobj, dtype=np.float32)  # (T, n_grayordinates)
    if matrix.ndim != 2:
        raise ValidationError(f"CIFTI dense series must be 2-D, got {matrix.ndim}-D")

    # brain-model axis: which grayordinates belong to which structure
    structures: dict[str, int] = {}
    names: list[str] = []
    try:
        axis = img.header.get_axis(1)
        for _slc, bm in axis.iter_structures():
            raw = str(bm.structure)
            short = raw.split(".")[-1].removeprefix("CIFTI_STRUCTURE_").lower()
            structures[short] = structures.get(short, 0) + int(bm.size)
            names.extend([raw] * int(bm.size))
    except Exception:
        structures = {}
        names = [f"grayord{i}" for i in range(matrix.shape[1])]

    tr = None
    try:
        series_axis = img.header.get_axis(0)
        tr = float(series_axis.step) / 1000.0  # CIFTI series step is in milliseconds
    except Exception:
        tr = None

    metadata: dict[str, Any] = {
        "space": "grayordinate",
        "cifti_structures": structures,
        "n_frames": int(matrix.shape[0]),
        "n_grayordinates": int(matrix.shape[1]),
    }
    if tr is not None:
        metadata["tr_seconds"] = tr
    return BrainRecording(
        data=matrix.T.copy(),  # (n_grayordinates, T)
        modality="fmri",
        sampling_rate=(1.0 / tr) if tr else None,
        channel_names=names,
        source_path=Path(path),
        source_format="cifti",
        units="bold",
        metadata=metadata,
    )


def load_ptseries(path: Path, modality: str | None) -> BrainRecording:
    """Load a CIFTI-2 parcellated time series as an ROI-series recording."""
    nib = _require_nibabel()
    modality = modality or "fmri"
    if modality != "fmri":
        raise ValidationError(f"CIFTI files are fmri recordings, got modality '{modality}'.")
    try:
        img = nib.load(str(path))
    except Exception as e:
        raise ValidationError(f"Cannot read CIFTI file {path.name}: {e}") from e
    if not isinstance(img, nib.Cifti2Image):
        raise ValidationError(f"{path.name} is not a CIFTI-2 image.")
    matrix = np.asanyarray(img.dataobj, dtype=np.float32)  # (T, n_parcels)
    if matrix.ndim != 2:
        raise ValidationError(f"CIFTI parcellated series must be 2-D, got {matrix.ndim}-D")

    names: list[str] = []
    try:
        parcels_axis = img.header.get_axis(1)
        names = [str(n) for n in parcels_axis.name]
    except Exception:
        names = []
    if len(names) != matrix.shape[1]:
        names = [f"parcel{i}" for i in range(matrix.shape[1])]

    tr = None
    try:
        series_axis = img.header.get_axis(0)
        tr = float(series_axis.step) / 1000.0  # CIFTI series step is in milliseconds
    except Exception:
        tr = None

    metadata: dict[str, Any] = {
        "space": "parcels",
        "n_frames": int(matrix.shape[0]),
        "n_parcels": int(matrix.shape[1]),
    }
    if tr is not None:
        metadata["tr_seconds"] = tr
    return BrainRecording(
        data=matrix.T.copy(),  # (n_parcels, T)
        modality="fmri",
        sampling_rate=(1.0 / tr) if tr else None,
        channel_names=names,
        source_path=Path(path),
        source_format="cifti-ptseries",
        units="bold",
        metadata=metadata,
    )
