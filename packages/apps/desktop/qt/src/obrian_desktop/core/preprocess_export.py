"""Derivative export — ``.npy`` + sidecar with a provenance record.

Split from ``preprocess.py`` to keep modules small; re-exported there for
backwards compatibility.

Writes are atomic (temp file + ``os.replace`` in the destination
filesystem). The ``.npy`` is committed first and the ``.npy.json`` sidecar
second; if the sidecar write fails the array file this call created is
removed again, so an incomplete pair is never left behind. Callers that
need collision-free destinations should resolve them via
``core.outputs.allocate_path``/``allocate_pair`` first.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from obrian_desktop.core.outputs import atomic_save_npy, atomic_write_text, remove_outputs
from obrian_desktop.core.provenance import build_provenance

# -- export ---------------------------------------------------------------------


def export_npy(
    rec: Any,
    out_path: str | Path,
    ops: list[dict[str, Any]] | None = None,
) -> Path:
    """Write ``data`` as ``.npy`` + ``<name>.npy.json`` sidecar for re-import.

    The sidecar carries a provenance record (source path, op parameters,
    software versions, timestamp) so the derivative stays traceable — the
    original recording is never modified.
    """
    out = Path(out_path)
    if out.suffix != ".npy":
        out = out.with_suffix(".npy")
    sidecar_path = out.with_suffix(".npy.json")
    pre_existing = out.exists()
    try:
        written = atomic_save_npy(out, rec.data)
        sidecar = _sidecar(rec, written, ops)
        atomic_write_text(sidecar_path, json.dumps(sidecar, indent=2))
    except Exception:
        # Roll back the array file only when this call created it — a
        # pre-existing destination (explicit overwrite) is user data.
        if not pre_existing:
            remove_outputs(out)
        raise
    return written


def _sidecar(rec: Any, out: Path, ops: list[dict[str, Any]] | None) -> dict[str, Any]:
    sidecar = {
        "sampling_rate": rec.sampling_rate,
        "modality": rec.modality,
        "channel_names": rec.channel_names,
        "channel_units": rec.channel_units,
        "channel_types": list(rec.channel_types) if rec.channel_types else None,
        "units": rec.units,
        "operations": [o.get("op") for o in rec.metadata.get("operations", [])],
        "provenance": build_provenance(
            source_path=getattr(rec, "source_path", None),
            output_path=out,
            output_format="npy+json-sidecar",
            method="obrian-desktop workbench",
            params={"ops": ops or []},
            source_kind=str(getattr(rec, "source_format", "") or rec.modality or ""),
        ),
    }
    return {k: v for k, v in sidecar.items() if v not in (None, [], "")}
