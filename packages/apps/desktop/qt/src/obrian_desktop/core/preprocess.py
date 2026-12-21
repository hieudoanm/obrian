"""Preprocessing workbench core — materialisation, op dispatch, preview.

Ops come from ``op_registry.OPS``: ``recording``-kind ops call
``BrainRecording`` methods; ``array``-kind ops transform the materialised
ndarray via ``signal_ops`` (scipy SOS filters, average reference, bad-
channel marking). Export lives in ``preprocess_export``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from obrian_desktop.core.op_registry import OPS, op_label, pipeline_issues
from obrian_desktop.core.preprocess_export import export_derivative
from obrian_desktop.core.preprocess_export import export_npy as export_npy
from obrian_desktop.core.signal_ops import ARRAY_OPS, apply_array_op

__all__ = [
    "ARRAY_OPS",
    "OPS",
    "apply_array_op",
    "apply_ops",
    "export_derivative",
    "export_npy",
    "materialise",
    "op_label",
    "pipeline_issues",
    "preview",
]


# -- materialise -----------------------------------------------------------------


def materialise(rec: Any) -> Any:
    """Return an array-backed copy of ``rec`` (loads file data if needed)."""
    if isinstance(rec.data, np.ndarray):
        return rec
    src = rec.source_path or (rec.data if isinstance(rec.data, (str, Path)) else None)
    if src is None:
        raise ValueError("Recording has no array data and no source path to load.")
    p = Path(src)
    if p.suffix.lower() in (".npy", ".npz"):
        from obrian_desktop.core.npz import select_array

        arr = np.asarray(select_array(p, key=(rec.metadata or {}).get("array")))
    else:
        arr = _materialise_mne(p, rec)
    return rec.model_copy(
        update={
            "data": arr,
            "metadata": {
                **rec.metadata,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            },
        }
    )


def _materialise_mne(path: Path, rec: Any) -> Any:
    import mne

    raw = mne.io.read_raw(path, preload=True, verbose="ERROR")
    picks = mne.pick_types(raw.info, meg=True, eeg=True, fnirs=True, seeg=True, ecog=True)
    return np.asarray(raw.get_data(picks=picks), dtype=np.float32)


# -- apply -----------------------------------------------------------------------


def apply_ops(rec: Any, ops: list[dict[str, Any]]) -> tuple[Any, list[str]]:
    """Run enabled ops in order; returns ``(recording, log_lines)``.

    ``recording``-kind ops call ``BrainRecording`` methods; ``array``-kind
    ops run on the materialised ndarray and merge metadata (reference,
    bad_channels, warnings). Disabled steps (``enabled: false``) are skipped.
    """
    out, log = materialise(rec), []
    for op in ops:
        if op.get("enabled") is False:
            continue
        key, p = op.get("key"), op.get("params", {})
        spec = OPS.get(key, {})
        if spec.get("kind") == "array" or key in ARRAY_OPS:
            out, warns = _apply_array(out, key, p)
            log.extend(f"warning: {w}" for w in warns)
        elif key == "crop":
            stop = p.get("stop_s")
            out = out.crop(
                start=float(p.get("start_s", 0) or 0),
                stop=float(stop) if stop not in (None, "") else None,
            )
        elif key == "resample":
            out = out.resample(float(p["to_hz"]), method=p.get("method", "fft"))
        elif key == "select_channels":
            names = [n.strip() for n in str(p.get("names", "")).split(",") if n.strip()]
            if names:
                out = out.select_channels(names)
        else:
            raise ValueError(f"Unknown preprocessing op '{key}'")
        log.append(op_label(op))
    out, bad_warns = _reconcile_bad_channels(out)
    log.extend(f"warning: {w}" for w in bad_warns)
    return out, log


def _reconcile_bad_channels(rec: Any) -> tuple[Any, list[str]]:
    """Keep ``metadata.bad_channels`` consistent with surviving channels.

    Marked-bad and removed-from-derivative are different states: channel
    selection may drop marked channels, in which case the derivative's bad
    list must not claim channels it no longer contains.
    """
    meta = rec.metadata or {}
    bad = list(meta.get("bad_channels") or [])
    names = list(rec.channel_names or [])
    if not bad or not names:
        return rec, []
    kept = [b for b in bad if b in names]
    dropped = [b for b in bad if b not in names]
    if kept == bad:
        return rec, []
    new_meta = {**meta, "bad_channels": kept}
    warns: list[str] = []
    if dropped:
        new_meta["bad_channels_removed"] = dropped
        warns.append(
            f"{len(dropped)} marked-bad channel(s) removed by channel "
            "selection — excluded from the derivative"
        )
    return rec.model_copy(update={"metadata": new_meta}), warns


def _apply_array(rec: Any, key: str, params: dict[str, Any]) -> tuple[Any, list[str]]:
    meta_existing = rec.metadata or {}
    data, meta, warns = apply_array_op(
        key,
        np.asarray(rec.data),
        rec.sampling_rate,
        params,
        list(rec.channel_names or []),
        list(rec.channel_types or []),
        list(meta_existing.get("bad_channels") or []),
        rec.modality,
    )
    if meta or warns:
        rec = rec.model_copy(update={"data": data, "metadata": {**(rec.metadata or {}), **meta}})
    return rec, warns


# -- preview -----------------------------------------------------------------------


def preview(rec: Any, ops: list[dict[str, Any]]) -> dict[str, Any]:
    """Cheap output-shape estimate without touching sample data."""
    n_ch = len(rec.channel_names) or (rec.shape[0] if rec.shape else 0)
    n_times = rec.metadata.get("n_times") or (rec.shape[-1] if rec.shape else 0)
    sr = rec.sampling_rate
    for op in ops:
        if op.get("enabled") is False:
            continue
        p = op.get("params", {})
        if op.get("key") == "resample" and sr:
            to = float(p.get("to_hz") or sr)
            if n_times:
                n_times = int(round(n_times * to / sr))
            sr = to
        elif op.get("key") == "crop" and sr and n_times:
            i0 = int(round(float(p.get("start_s", 0) or 0) * sr))
            stop = p.get("stop_s")
            i1 = n_times if stop in (None, "") else int(round(float(stop) * sr))
            n_times = max(0, min(n_times, i1) - min(n_times, i0))
        elif op.get("key") == "select_channels":
            names = [n.strip() for n in str(p.get("names", "")).split(",") if n.strip()]
            if names and rec.channel_names:
                n_ch = len([n for n in names if n in rec.channel_names])
    dur = n_times / sr if sr and n_times else None
    info = {
        "n_channels": n_ch,
        "n_times": int(n_times),
        "sampling_rate": sr,
        "duration_s": round(dur, 3) if dur is not None else None,
    }
    info.update(_memory_estimate(rec, n_ch, n_times))
    return info


def _memory_estimate(rec: Any, n_ch: int, n_times: int) -> dict[str, Any]:
    """Approximate output memory: dense array + one float64 work copy."""
    from obrian_desktop.core.memory import (
        dtype_size,
        fmt_bytes,
        headroom_check,
    )

    dtype = (rec.metadata or {}).get("dtype") or "float32"
    item = dtype_size(dtype)
    array_b = n_ch * int(n_times) * item
    work_b = n_ch * int(n_times) * 8
    est = array_b + work_b
    check = headroom_check(est)
    return {
        "est_bytes": est,
        "est_text": f"≈{fmt_bytes(est)}",
        "memory_level": check["level"],
    }
