"""Derivative export — ``.npy`` + sidecar with a provenance record.

Split from ``preprocess.py`` to keep modules small; re-exported there for
backwards compatibility.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
    import numpy as np

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix != ".npy":
        out = out.with_suffix(".npy")
    np.save(out, np.asarray(rec.data))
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
    sidecar = {k: v for k, v in sidecar.items() if v not in (None, [], "")}
    out.with_suffix(".npy.json").write_text(json.dumps(sidecar, indent=2))
    return out
