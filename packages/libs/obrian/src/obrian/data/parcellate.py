"""Atlas-based parcellation of voxel-space fMRI recordings.

Turns a 4-D voxel recording (``(X, Y, Z, T)`` with the scanner affine, e.g.
from a ``.nii.gz`` file) into a parcellated ROI time series — the input
contract most fMRI foundation models expect (BrainLM A424-style ``.npy``,
CortexMAE Schaefer-400, BrainHarmony, …).

The heavy lifting is nilearn's ``NiftiLabelsMasker`` (mean signal per atlas
label, with resampling when the atlas and volume grids disagree). Atlas
volumes are fetched once by nilearn into ``~/nilearn_data`` (the Schaefer-2018
atlas is ~250 MB on first use) — nothing is bundled with obrian.

Scheme registry is deliberately explicit: a scheme is only listed when its
atlas is programmatically fetchable and the label semantics match what the
models were trained on. Atlases that need registration machinery beyond
volumetric relabelling (surface-projected flat-maps, model-specific fusion
schemes) are rejected with an explanation rather than approximated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from obrian.core.exceptions import ValidationError
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording


@dataclass(frozen=True)
class ParcellationScheme:
    """One fetchable volumetric atlas."""

    id: str
    n_rois: int
    description: str
    fetcher: str  # key into _FETCHERS
    fetcher_kwargs: dict[str, Any]


def _fetch_schaefer(n_rois: int, yeo_networks: int, data_dir):
    from nilearn import datasets

    return datasets.fetch_atlas_schaefer_2018(
        n_rois=n_rois,
        yeo_networks=yeo_networks,
        resolution_mm=1,
        data_dir=data_dir,
        verbose=0,
    )


_FETCHERS = {"schaefer2018": _fetch_schaefer}

SCHEMES: dict[str, ParcellationScheme] = {
    "schaefer100": ParcellationScheme(
        id="schaefer100",
        n_rois=100,
        description="Schaefer-2018 100-parcel atlas (Yeo 7 networks), MNI152 — "
        "the BrainMass/BrainGFM input scheme",
        fetcher="schaefer2018",
        fetcher_kwargs={"n_rois": 100, "yeo_networks": 7},
    ),
    "schaefer400": ParcellationScheme(
        id="schaefer400",
        n_rois=400,
        description="Schaefer-2018 400-parcel atlas (Yeo 7 networks), MNI152 — "
        "the CortexMAE/BrainHarmony input scheme",
        fetcher="schaefer2018",
        fetcher_kwargs={"n_rois": 400, "yeo_networks": 7},
    ),
    "schaefer1000": ParcellationScheme(
        id="schaefer1000",
        n_rois=1000,
        description="Schaefer-2018 1000-parcel atlas (Yeo 7 networks), MNI152 — "
        "the CortexMAE-Schaefer1000 input scheme",
        fetcher="schaefer2018",
        fetcher_kwargs={"n_rois": 1000, "yeo_networks": 7},
    ),
}

#: Schemes models need that volumetric parcellation cannot honestly produce.
#: Keyed by atlas name with the reason, for actionable error messages.
UNSUPPORTED_SCHEMES = {
    "a424": "the A424 parcellation is a BrainLM-specific volumetric scheme whose "
    "label map is not published in a fetchable form — use the authors' extracted "
    "series or the upstream BrainLM preprocessing pipeline",
    "gordon333": "the Gordon-333 surface parcellation requires CIFTI/fsLR surface "
    "projections, not volumetric relabelling",
    "schaefer400+tian50": "the 450-ROI fusion scheme (Schaefer-400 cortical + Tian-50 "
    "subcortical) requires merging two atlases — fetch "
    "support is planned; parcellate cortical-only with schaefer400 meanwhile",
}


def list_schemes() -> list[str]:
    """Parcellation scheme ids accepted by :func:`parcellate_recording`."""
    return sorted(SCHEMES)


def parcellate_recording(
    recording: BrainRecording,
    scheme: str,
    *,
    atlas_dir: Any = None,
    atlas_img: Any = None,
) -> BrainRecording:
    """Parcellate a voxel-space fMRI recording into an ROI time series.

    Args:
        recording: 4-D voxel recording ``(X, Y, Z, T)`` carrying the scanner
            affine in ``metadata['affine']`` (as produced by the NIfTI loader).
        scheme: one of :func:`list_schemes` (e.g. ``"schaefer400"``).
        atlas_dir: nilearn data cache directory (default: nilearn's own).
        atlas_img: pre-loaded nibabel label image — bypasses fetching
            (tests, custom atlases); must carry exactly ``scheme.n_rois`` labels.

    Returns:
        New recording with data ``(n_rois, T)``, ROI channel names and
        provenance of the parcellation in metadata. The input is untouched.
    """
    if recording.modality != "fmri":
        raise ValidationError(
            f"parcellation applies to fmri voxel recordings, got '{recording.modality}'."
        )
    if scheme in UNSUPPORTED_SCHEMES:
        raise ValidationError(
            f"parcellation scheme '{scheme}' is not supported: {UNSUPPORTED_SCHEMES[scheme]}."
        )
    if scheme not in SCHEMES:
        raise ValidationError(
            f"unknown parcellation scheme '{scheme}'. Available: {list_schemes()}; "
            f"known-but-unsupported: {sorted(UNSUPPORTED_SCHEMES)}."
        )
    sch = SCHEMES[scheme]

    arr = np.asarray(recording.data, dtype=np.float32)
    if arr.ndim != 4:
        raise ValidationError(
            f"parcellation expects a 4-D voxel recording (X, Y, Z, T), got shape {arr.shape} — "
            "already-parcellated series need no parcellation."
        )
    affine = recording.metadata.get("affine")
    if affine is None:
        raise ValidationError(
            "recording carries no voxel affine — parcellation needs the spatial "
            "mapping (load NIfTI through obrian's loader, or set metadata['affine'])."
        )

    try:
        import nibabel as nib
    except ImportError as e:
        raise ValidationError(f"Parcellation requires nibabel. {install_hint('nifti')}") from e
    try:
        from nilearn.maskers import NiftiLabelsMasker
    except ImportError as e:
        raise ValidationError(f"Parcellation requires nilearn. {install_hint('parcellate')}") from e

    if atlas_img is None:
        atlas = _FETCHERS[sch.fetcher](data_dir=atlas_dir, **sch.fetcher_kwargs)
        atlas_img = atlas.maps
    img = nib.Nifti1Image(arr, np.asarray(affine, dtype=np.float64))

    masker = NiftiLabelsMasker(labels_img=atlas_img)
    ts = masker.fit_transform(img).T.astype(np.float32)  # (n_labels, T)
    if ts.shape[0] != sch.n_rois and atlas_img is None:
        raise ValidationError(
            f"atlas produced {ts.shape[0]} signals, expected {sch.n_rois} — "
            "the volume/atlas spaces may be inconsistent."
        )

    metadata = dict(recording.metadata)
    metadata["operations"] = list(recording.metadata.get("operations", [])) + [
        {
            "op": "parcellate",
            "scheme": scheme,
            "n_rois": int(ts.shape[0]),
            "method": "nilearn.NiftiLabelsMasker (mean signal per label)",
        }
    ]
    metadata["space"] = "parcellated"
    metadata["parcellation"] = scheme
    return BrainRecording(
        data=ts,
        modality="fmri",
        sampling_rate=recording.sampling_rate,
        channel_names=[f"{scheme}_roi{i}" for i in range(ts.shape[0])],
        units=recording.units,
        source_format="parcellated",
        metadata=metadata,
    )
