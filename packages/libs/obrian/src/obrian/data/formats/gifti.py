"""GIFTI surface data ingestion.

GIFTI files come in three honest kinds, and the loader treats them
differently: *data* files (``.func.gii`` — one array per timepoint over
surface vertices) ingest as ``(vertices, T)`` recordings; *geometry* files
(``.surf.gii`` — pointset+triangle meshes) and *label* files (parcellation
atlases) are rejected with explanations, because neither is a recording.
GIFTI carries no standardised sampling rate — ``sampling_rate`` stays None
rather than being guessed.
"""

from __future__ import annotations

from pathlib import Path

from obrian.core.exceptions import ValidationError
from obrian.data.recording import BrainRecording

_GEOMETRY_INTENTS = {1008, 1009}  # POINTSET, TRIANGLE
_LABEL_INTENT = 1002


def load_gifti(path: Path, modality: str | None) -> BrainRecording:
    try:
        import numpy as np
    except ImportError as e:  # pragma: no cover
        raise ValidationError("Reading GIFTI files requires NumPy.") from e
    try:
        import nibabel as nib
    except ImportError as e:
        from obrian.core.release import install_hint

        raise ValidationError(
            f"Reading GIFTI files requires nibabel. {install_hint('nifti')}"
        ) from e

    modality = modality or "fmri"
    if modality != "fmri":
        raise ValidationError(
            f"GIFTI surface series are fmri recordings, got modality '{modality}'."
        )
    try:
        img = nib.load(str(path))
    except Exception as e:
        raise ValidationError(f"Cannot read {path.name} as GIFTI data: {e}") from e

    intents = {int(a.intent) for a in img.darrays}
    if intents & _GEOMETRY_INTENTS:
        raise ValidationError(
            f"{path.name} is a surface geometry file (mesh coordinates/triangles), "
            "not a recording — there is no time series to ingest. Surface data "
            "series (.func.gii) are supported."
        )
    if intents == {_LABEL_INTENT}:
        raise ValidationError(
            f"{path.name} is a label file (a parcellation atlas), not a recording."
        )

    data_arrays = [
        a for a in img.darrays if int(a.intent) not in _GEOMETRY_INTENTS | {_LABEL_INTENT}
    ]
    if not data_arrays:
        raise ValidationError(f"{path.name} carries no data arrays.")
    widths = {a.data.shape[-1] for a in data_arrays if a.data.ndim > 0}
    if len(widths) > 1:
        raise ValidationError(
            f"{path.name} mixes data arrays of different widths {sorted(widths)} — "
            "cannot form a consistent series."
        )
    # one array per timepoint, each (n_vertices,) -> (n_vertices, T)
    columns = []
    for a in data_arrays:
        col = np.asarray(a.data, dtype=np.float32).reshape(-1)
        columns.append(col)
    lengths = {c.shape[0] for c in columns}
    if len(lengths) > 1:
        raise ValidationError(
            f"{path.name} mixes arrays over different vertex counts {sorted(lengths)}."
        )
    if len(columns) < 2:
        raise ValidationError(
            f"{path.name} holds a single spatial map, not a time series — "
            "statistical/shape maps are outside ingestion."
        )
    arr = np.ascontiguousarray(np.column_stack(columns))  # (n_vertices, T)
    n_vertices = arr.shape[0]

    metadata: dict = {
        "space": "surface",
        "n_vertices": int(n_vertices),
        "n_frames": int(arr.shape[1]),
    }
    try:
        structure = img.meta.get("AnatomicalStructurePrimary")
        if structure:
            metadata["anatomical_structure"] = str(structure)
    except Exception:
        pass

    return BrainRecording(
        data=arr,
        modality="fmri",
        sampling_rate=None,  # GIFTI carries no standardised TR — never guessed
        channel_names=[f"v{i}" for i in range(n_vertices)],
        source_path=path,
        source_format="gifti",
        metadata=metadata,
    )
