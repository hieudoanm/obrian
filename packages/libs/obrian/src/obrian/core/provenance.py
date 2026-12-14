"""Execution provenance: record what ran, on what, with which inputs.

Never record recording *contents* — only metadata.
"""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def collect_provenance(
    *,
    model_id: str,
    model_version: str,
    checkpoint_hash: str | dict[str, str] | None,
    checkpoint_revisions: dict[str, str | None] | None = None,
    device: str,
    input_format: str,
    modality: str | None,
    sampling_rate: float | None,
    requested_device: str | None = None,
    backend: str | None = None,
    output_shape: list[int] | None = None,
    output_dtype: str | None = None,
    preprocessing: dict[str, Any] | None = None,
    inference_params: dict[str, Any] | None = None,
    recording_id: str | None = None,
    source_path: str | None = None,
    operations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    import importlib.metadata

    def _ver(pkg: str) -> str | None:
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "model_id": model_id,
        "model_version": model_version,
        "checkpoint_hash": checkpoint_hash,
        "checkpoint_revisions": checkpoint_revisions,
        "runtime_version": _ver("obrian"),
        "python_version": platform.python_version(),
        "torch_version": _ver("torch"),
        "device": device,
        "requested_device": requested_device,
        "backend": backend,
        "input_format": input_format,
        "modality": modality,
        "sampling_rate": sampling_rate,
        "output_shape": output_shape,
        "output_dtype": output_dtype,
        "preprocessing": preprocessing or {},
        "inference_params": inference_params or {},
        "recording_id": recording_id,
        "source_path": source_path,
        "operations": operations or [],
        "timestamp": datetime.now(UTC).isoformat(),
    }


def write_provenance(provenance: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(provenance, indent=2))


_OUTPUT_ARRAY_KEYS = (
    "embeddings",
    "tokens",
    "cls_tokens",
    "mean_patch_embeddings",
)


def write_run_output(result: dict[str, Any], out_path: Path, meta_path: Path | None = None) -> None:
    """Save an encode result: embedding arrays to ``out_path`` (.npz),
    provenance JSON to ``meta_path``. Writes are atomic (tmp + rename)."""
    import os

    import numpy as np

    from obrian.core.exceptions import ValidationError

    output = result.get("output") or {}
    arrays: dict[str, np.ndarray] = {}
    for key in _OUTPUT_ARRAY_KEYS:
        value = output.get(key)
        if value is None:
            continue
        if hasattr(value, "detach"):  # torch tensor
            value = value.detach().cpu()
        arrays[key] = np.asarray(value)
    if not arrays:
        raise ValidationError("Encode result contains no array output to save.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        with tmp.open("wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)

    provenance = result.get("provenance")
    if meta_path is not None:
        if provenance is None:
            raise ValidationError("Encode result has no provenance to write.")
        write_provenance(provenance, Path(meta_path))
