"""Derivative export — ``.npy`` + sidecar with a provenance record.

Split from ``preprocess.py`` to keep modules small; re-exported there for
backwards compatibility.

Writes are atomic (temp file + ``os.replace`` in the destination
filesystem). The ``.npy`` is committed first and the ``.npy.json`` sidecar
second; if the sidecar write fails the array file this call created is
removed again, so an incomplete pair is never left behind. Callers that
need collision-free destinations should resolve them via
``core.outputs.allocate_path``/``allocate_pair`` first.

Metadata contract (``.npy`` + ``.json`` sidecar): preserves sampling rate,
modality, channel names/units/types, per-channel positions, physical units,
user annotations (via ``extra``), processing provenance, and an explicit
``format_limitations`` list naming what this lightweight format cannot
carry (montage details, sensor geometry frames, file-native events,
volume affines). Unsupported metadata is declared, never silently dropped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from obrian_desktop.core.outputs import atomic_save_npy, atomic_write_text, remove_outputs
from obrian_desktop.core.provenance import build_provenance

#: What the npy+json derivative format cannot preserve — surfaced in every
#: sidecar so consumers know the representation is lossy by design.
FORMAT_LIMITATIONS = [
    "montage and sensor-geometry details beyond per-channel positions",
    "device-to-head / digitisation transforms",
    "file-native events (user annotations are included when supplied)",
    "volume affines and spatial metadata for image derivatives",
    "original acquisition header fields not mapped onto the sidecar",
]

# -- export ---------------------------------------------------------------------


def export_npy(
    rec: Any,
    out_path: str | Path,
    ops: list[dict[str, Any]] | None = None,
    *,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``data`` as ``.npy`` + ``<name>.npy.json`` sidecar for re-import.

    The sidecar carries a provenance record (source path, op parameters,
    software versions, timestamp) so the derivative stays traceable — the
    original recording is never modified. ``extra`` merges caller-supplied
    metadata (e.g. user annotations) into the sidecar.
    """
    out = Path(out_path)
    if out.suffix != ".npy":
        out = out.with_suffix(".npy")
    sidecar_path = out.with_suffix(".npy.json")
    pre_existing = out.exists()
    try:
        written = atomic_save_npy(out, rec.data)
        _validate_written(written, rec)
        sidecar = _sidecar(rec, written, ops, extra)
        atomic_write_text(sidecar_path, json.dumps(_jsonable(sidecar), indent=2))
    except Exception:
        # Roll back the array file only when this call created it — a
        # pre-existing destination (explicit overwrite) is user data.
        if not pre_existing:
            remove_outputs(out)
        raise
    return written


def _validate_written(path: Path, rec: Any) -> None:
    """Reopen the array header and check shape/dtype against the source."""
    import numpy as np

    # header-only read — never materialises the array during validation
    with path.open("rb") as fh:
        np.lib.format.read_magic(fh)
        shape, _fortran, dtype = np.lib.format.read_array_header_1_0(fh)
    expected = np.asarray(rec.data)
    if tuple(shape) != tuple(expected.shape):
        raise RuntimeError(f"Export validation failed: shape {shape} != {expected.shape}")
    if dtype != expected.dtype:
        raise RuntimeError(f"Export validation failed: dtype {dtype} != {expected.dtype}")


def _sidecar(
    rec: Any, out: Path, ops: list[dict[str, Any]] | None, extra: dict[str, Any] | None
) -> dict[str, Any]:
    meta = rec.metadata or {}
    sidecar = {
        "schema": "obrian.derivative/1",
        "sampling_rate": rec.sampling_rate,
        "modality": rec.modality,
        "channel_names": rec.channel_names,
        "channel_units": rec.channel_units,
        "channel_types": list(rec.channel_types) if rec.channel_types else None,
        "channel_positions": (
            [list(map(float, p)) for p in rec.channel_positions]
            if getattr(rec, "channel_positions", None)
            else None
        ),
        "units": rec.units,
        "bad_channels": list(meta.get("bad_channels") or []) or None,
        "reference": meta.get("reference"),
        "reference_channels": meta.get("reference_channels"),
        "reference_excluded": meta.get("reference_excluded"),
        "n_times": meta.get("n_times"),
        "duration_s": meta.get("duration_s"),
        "annotations": meta.get("annotations"),
        "operations": [o.get("op") for o in meta.get("operations", [])],
        "format_limitations": FORMAT_LIMITATIONS,
        "provenance": build_provenance(
            source_path=getattr(rec, "source_path", None),
            output_path=out,
            output_format="npy+json-sidecar",
            method="obrian-desktop workbench",
            params={"ops": ops or []},
            source_kind=str(getattr(rec, "source_format", "") or rec.modality or ""),
        ),
    }
    if extra:
        sidecar.update({k: v for k, v in extra.items() if not _blank(v)})
    return {k: v for k, v in sidecar.items() if not _blank(v)}


def _jsonable(v: Any) -> Any:
    """Coerce numpy scalars/arrays to JSON-native types for the sidecar."""
    import numpy as np

    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _blank(v: Any) -> bool:
    if v is None or v == "":
        return True
    if isinstance(v, (list, tuple, dict, str)) and not v:
        return True
    try:
        return bool(getattr(v, "size", 1) == 0)
    except Exception:
        return False


def export_derivative(
    rec: Any,
    out_path: str | Path,
    ops: list[dict[str, Any]] | None = None,
    *,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Format-aware derivative export.

    MNE-native EEG-family recordings go to ``.fif`` (names, types, sfreq,
    loc vectors, annotations preserved); fNIRS recordings with full probe
    geometry go to ``.snirf`` when the destination asks for it; everything
    else stays on the verified ``.npy`` + JSON-sidecar path. The returned
    path carries the chosen extension.
    """
    from obrian_desktop.core.mne_export import can_export_fif, export_fif
    from obrian_desktop.core.snirf_export import export_snirf

    if Path(out_path).suffix.lower() == ".snirf":
        return export_snirf(rec, out_path, ops, extra=extra)
    if can_export_fif(rec):
        try:
            return export_fif(rec, out_path, ops, extra=extra)
        except ImportError:
            pass  # mne missing → fall back to npy
    return export_npy(rec, out_path, ops, extra=extra)
