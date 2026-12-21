"""Preprocessing workbench core — op registry, array materialisation, npy export.

Ops wrap ``BrainRecording`` transforms (crop / resample / select_channels).
File-backed recordings are materialised to arrays first (NumPy direct,
MNE ``preload=True`` with the loader's channel picks). Export writes the
``.npy`` + ``.npy.json`` sidecar pair the SDK loader understands, so
preprocessed output can be re-imported into the library.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# -- op registry ---------------------------------------------------------------

OPS: dict[str, dict[str, Any]] = {
    "crop": {
        "label": "Crop (time)",
        "params": [
            {"key": "start_s", "label": "Start (s)", "kind": "number", "default": 0.0},
            {"key": "stop_s", "label": "Stop (s, blank = end)", "kind": "text", "default": ""},
        ],
    },
    "resample": {
        "label": "Resample",
        "params": [
            {"key": "to_hz", "label": "Target Hz", "kind": "number", "default": 128.0},
            {
                "key": "method",
                "label": "Method",
                "kind": "choice",
                "choices": ["fft", "polyphase"],
                "default": "fft",
            },
        ],
    },
    "select_channels": {
        "label": "Select channels",
        "params": [
            {
                "key": "names",
                "label": "Names (comma-sep, blank = keep all)",
                "kind": "text",
                "default": "",
            },
        ],
    },
}


def op_label(op: dict[str, Any]) -> str:
    """Human-readable one-liner for an op instance."""
    key, p = op["key"], op.get("params", {})
    if key == "crop":
        stop = p.get("stop_s")
        return f"Crop {p.get('start_s', 0)}s → {stop if stop not in (None, '') else 'end'}"
    if key == "resample":
        return f"Resample → {p.get('to_hz')} Hz ({p.get('method', 'fft')})"
    if key == "select_channels":
        names = [n.strip() for n in str(p.get("names", "")).split(",") if n.strip()]
        if not names:
            return "Select channels (all)"
        plural = "s" if len(names) != 1 else ""
        return f"Select {len(names)} channel{plural}"
    return key


# -- materialise / apply ---------------------------------------------------------


def materialise(rec: Any) -> Any:
    """Return an array-backed copy of ``rec`` (loads file data if needed)."""
    import numpy as np

    if isinstance(rec.data, np.ndarray):
        return rec
    src = rec.source_path or (rec.data if isinstance(rec.data, (str, Path)) else None)
    if src is None:
        raise ValueError("Recording has no array data and no source path to load.")
    p = Path(src)
    if p.suffix.lower() in (".npy", ".npz"):
        arr = np.load(p)
        if not isinstance(arr, np.ndarray):
            arr = arr[arr.files[0]]
        arr = np.asarray(arr)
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
    import numpy as np

    raw = mne.io.read_raw(path, preload=True, verbose="ERROR")
    picks = mne.pick_types(raw.info, meg=True, eeg=True, fnirs=True, seeg=True, ecog=True)
    return np.asarray(raw.get_data(picks=picks), dtype=np.float32)


def apply_ops(rec: Any, ops: list[dict[str, Any]]) -> tuple[Any, list[str]]:
    """Run ops in order; returns ``(recording, log_lines)``."""
    out, log = materialise(rec), []
    for op in ops:
        key, p = op.get("key"), op.get("params", {})
        if key == "crop":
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
    return out, log


def preview(rec: Any, ops: list[dict[str, Any]]) -> dict[str, Any]:
    """Cheap output-shape estimate without touching sample data."""
    n_ch = len(rec.channel_names) or (rec.shape[0] if rec.shape else 0)
    n_times = rec.metadata.get("n_times") or (rec.shape[-1] if rec.shape else 0)
    sr = rec.sampling_rate
    for op in ops:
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
    return {
        "n_channels": n_ch,
        "n_times": int(n_times),
        "sampling_rate": sr,
        "duration_s": round(dur, 3) if dur is not None else None,
    }


# -- export ---------------------------------------------------------------------


def export_npy(rec: Any, out_path: str | Path) -> Path:
    """Write ``data`` as ``.npy`` + ``<name>.npy.json`` sidecar for re-import."""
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
        "units": rec.units,
        "operations": [o.get("op") for o in rec.metadata.get("operations", [])],
    }
    sidecar = {k: v for k, v in sidecar.items() if v not in (None, [], "")}
    out.with_suffix(".npy.json").write_text(json.dumps(sidecar, indent=2))
    return out
