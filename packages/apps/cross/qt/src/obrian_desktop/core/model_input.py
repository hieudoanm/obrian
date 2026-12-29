"""Model input inspection — what a model will actually receive.

Builds a structured, JSON-safe description of the effective model input
*before* inference runs: source recording fingerprint and metadata, the
adapter-declared transformations (from the manifest contract — never
invented), and the final tensor slot. Fields that cannot be known without
executing the model are recorded as unknown with an explicit note rather
than guessed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

SCHEMA = "obrian.model-input/1"

#: Files larger than this get a bounded head+tail fingerprint instead of
#: a full-stream hash (keeps batch inference responsive on big recordings).
_FILE_HASH_LIMIT = 512 * 1024 * 1024
#: Bound on fingerprint hashing for in-memory arrays.
_ARRAY_HASH_BYTES = 64 * 1024 * 1024


def _fingerprint(recording: Any) -> dict[str, Any]:
    """Content fingerprint of the source: sha256 for files, bounded hash for arrays."""
    src = getattr(recording, "source_path", None)
    if src:
        path = Path(src)
        size = path.stat().st_size if path.exists() else 0
        if size > _FILE_HASH_LIMIT:
            # bounded fingerprint for very large files: head+tail+size
            h = hashlib.sha256()
            with path.open("rb") as fh:
                h.update(fh.read(1 << 24))
                if size > (1 << 25):
                    fh.seek(-min(size, 1 << 24), 2)
                    h.update(fh.read(1 << 24))
            return {
                "kind": "file",
                "path": str(src),
                "sha256": h.hexdigest(),
                "bounded": True,
                "size_bytes": size,
            }
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return {"kind": "file", "path": str(src), "sha256": h.hexdigest(), "size_bytes": size}
    data = getattr(recording, "data", None)
    try:
        import numpy as np

        arr = np.asarray(data)
    except Exception:
        return {"kind": "unknown"}
    if arr.size == 0:
        return {
            "kind": "array",
            "sha256": hashlib.sha256(b"").hexdigest(),
            "shape": list(arr.shape),
        }
    flat = arr.reshape(-1) if arr.ndim else arr.ravel()
    n = flat.size
    take = min(n, _ARRAY_HASH_BYTES // max(flat.dtype.itemsize, 1))
    head = flat[:take].tobytes()
    tail = flat[-take:].tobytes() if take < n else b""
    h = hashlib.sha256(head + b"|" + tail + str(arr.shape).encode() + str(arr.dtype).encode())
    return {
        "kind": "array",
        "sha256": h.hexdigest(),
        "bounded": take < n,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
    }


def inspect_model_input(
    recording: Any,
    manifest: Any,
    device: str | None = None,
    compatibility: Any | None = None,
) -> dict[str, Any]:
    """Describe the effective model input for ``recording`` + ``manifest``.

    Only fields backed by real data are populated: the source recording's
    own metadata, the manifest's declared ``input``/``preprocessing``
    contract, and the compatibility report when supplied. The tensor that
    reaches the model cannot be known without running the adapter, so the
    ``final_input`` block records that explicitly.
    """
    data = getattr(recording, "data", None)
    shape: list[int] | None = None
    dtype: str | None = None
    try:
        import numpy as np

        arr = np.asarray(data) if not isinstance(data, Path) else None
        if arr is not None and arr.size:
            shape, dtype = list(arr.shape), str(arr.dtype)
    except Exception:
        pass
    rec_shape = list(getattr(recording, "shape", None) or shape or [])

    spec_in = getattr(manifest, "input", None)
    spec_pre = getattr(manifest, "preprocessing", None)

    def _dump(model: Any) -> dict[str, Any]:
        if model is None:
            return {}
        if isinstance(model, dict):
            return dict(model)
        dump = getattr(model, "model_dump", None)
        return dump(mode="json", exclude_none=True) if callable(dump) else dict(model)

    warnings: list[str] = []
    if compatibility is not None:
        warnings = [
            (
                f"{getattr(f, 'level', getattr(f, 'severity', '?'))}:"
                f"{getattr(f, 'field', '')} {getattr(f, 'message', '')}"
            ).strip()
            for f in getattr(compatibility, "findings", [])
        ]

    adapter = getattr(manifest, "adapter", None) or {}
    return {
        "schema": SCHEMA,
        "model": {
            "id": getattr(manifest, "id", None),
            "version": getattr(manifest, "version", None),
            "adapter": adapter.get("name") or adapter.get("module") or adapter,
        },
        "device": device or "unknown",
        "source_recording": {
            "modality": getattr(recording, "modality", None),
            "sampling_rate_hz": getattr(recording, "sampling_rate", None),
            "channel_names": list(getattr(recording, "channel_names", None) or []),
            "channel_types": list(getattr(recording, "channel_types", None) or []),
            "channel_units": list(getattr(recording, "channel_units", None) or []),
            "shape": rec_shape or shape,
            "dtype": dtype or str(getattr(recording, "dtype", "") or ""),
            "n_channels": getattr(recording, "n_channels", None) or (shape[0] if shape else None),
            "duration_s": getattr(recording, "duration", None),
            "fingerprint": _fingerprint(recording),
        },
        "adapter_contract": {
            "input": _dump(spec_in),
            "preprocessing": _dump(spec_pre),
        },
        "compatibility": {
            "status": getattr(compatibility, "status", None),
            "warnings": warnings,
        },
        "final_input": {
            "known": False,
            "note": (
                "The exact tensor shape/dtype reaching the model is only "
                "known after encode; inspect the saved result's provenance "
                "for the executed preprocessing record."
            ),
        },
        "limitations": [
            "Adapter-side channel picking, windowing and scaling are declared "
            "in adapter_contract but the concrete applied values are recorded "
            "in the result provenance, not predicted here."
        ],
    }


def stamp_result_manifest(result: Any, recording: Any, manifest: Any) -> None:
    """Enrich ``result.provenance`` with the reproducibility manifest (A4).

    Adds the recording fingerprint, source snapshot and adapter identity
    under ``provenance["input_manifest"]`` — additive only, never removes
    SDK-collected fields. Safe to call on results lacking provenance.
    """
    try:
        prov = result.provenance
    except Exception:
        return
    if not isinstance(prov, dict):
        return
    adapter = getattr(manifest, "adapter", None) or {}
    prov["input_manifest"] = {
        "schema": SCHEMA,
        "recording": inspect_model_input(recording, manifest)["source_recording"],
        "adapter": {
            "module": adapter.get("module") if isinstance(adapter, dict) else None,
            "class": adapter.get("class") if isinstance(adapter, dict) else None,
        },
        "model_id": getattr(manifest, "id", None),
        "obrian_desktop": __import__("importlib.metadata", fromlist=["x"]).version("obrian-desktop")
        if _pkg_installed("obrian-desktop")
        else None,
    }
    prov["input_manifest"] = {k: v for k, v in prov["input_manifest"].items() if v is not None}


def _pkg_installed(name: str) -> bool:
    try:
        __import__("importlib.metadata", fromlist=["x"]).version(name)
        return True
    except Exception:
        return False
