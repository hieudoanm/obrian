"""MNE-FIF derivative export — established format for EEG-family signals.

Used when the source recording is MNE-native (``.fif/.edf/.bdf/.vhdr/
.snirf/.nir/.hdr``) and the modality maps cleanly onto MNE channel types.
Preserves channel names/types, sampling rate, data values, per-channel
``loc`` vectors when present, and user annotations as MNE Annotations.
A ``.json`` provenance sidecar is written alongside, matching the
``<file>.<ext>.json`` convention the inspector already reads.

Modality → default MNE channel type. Modalities outside this map (meg,
fnirs, fmri, volumes) stay on the ``.npy``+sidecar path — see
``preprocess_export`` for the lightweight-format limitations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from obrian_desktop.core.outputs import atomic_write_text, remove_outputs
from obrian_desktop.core.provenance import build_provenance

#: source suffixes that imply an MNE-native recording
MNE_SOURCE_SUFFIXES = {".fif", ".edf", ".bdf", ".vhdr", ".snirf", ".nir", ".hdr"}

#: modality → MNE channel type used when the recording lacks explicit types
_MODALITY_TYPE = {
    "eeg": "eeg",
    "ieeg": "seeg",
    "eeg_ecog": "ecog",
    "seeg": "seeg",
    "ecog": "ecog",
    "eog": "eog",
    "emg": "emg",
}


def fif_modality(modality: str | None) -> str | None:
    """MNE channel type for ``modality``, or ``None`` when unsupported."""
    return _MODALITY_TYPE.get((modality or "").lower())


def can_export_fif(rec: Any) -> bool:
    """True when this recording is a good FIF candidate."""
    src = str(getattr(rec, "source_path", "") or "")
    suffix = Path(src).suffix.lower()
    return suffix in MNE_SOURCE_SUFFIXES and fif_modality(rec.modality) is not None


def export_fif(
    rec: Any,
    out_path: str | Path,
    ops: list[dict[str, Any]] | None = None,
    *,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``rec`` as ``.fif`` + ``.fif.json`` provenance sidecar.

    The FIF is written to a temp sibling then moved into place; on any
    failure the partial file is removed. Never touches the source.
    """
    import mne

    from obrian_desktop.core.preprocess import materialise

    out = Path(out_path)
    if out.suffix != ".fif":
        out = out.with_suffix(".fif")
    rec = materialise(rec)  # file-backed sources carry a path, not an array
    data = np.asarray(rec.data, dtype=np.float64)
    n_ch = data.shape[-2] if data.ndim >= 2 else data.shape[0]
    names = list(rec.channel_names or []) or [f"ch{i}" for i in range(n_ch)]
    types = list(rec.channel_types or [])
    if len(types) != n_ch:
        types = [fif_modality(rec.modality) or "eeg"] * n_ch
    info = mne.create_info(names, float(rec.sampling_rate or 1.0), ch_types=types)
    _set_positions(info, rec)
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    _set_annotations(raw, extra)

    sidecar_path = out.with_suffix(".fif.json")
    pre_existing = out.exists()
    tmp = out.with_name(f".{out.stem}.tmp.fif")
    try:
        raw.save(tmp, overwrite=True, verbose="ERROR")
        tmp.replace(out)
        sidecar = _sidecar(rec, out, ops, extra)
        atomic_write_text(sidecar_path, json.dumps(sidecar, indent=2))
    except Exception:
        tmp.unlink(missing_ok=True)
        if not pre_existing:
            remove_outputs(out)
        raise
    return out


def _set_positions(info: Any, rec: Any) -> None:
    """Restore MNE ``loc`` vectors when the recording carries 12-vectors."""
    pos = getattr(rec, "channel_positions", None) or []
    if not pos or len(pos) != len(info["chs"]):
        return
    for ch, vec in zip(info["chs"], pos, strict=False):
        if len(vec) == 12:
            ch["loc"] = np.asarray(vec, dtype=float)
        elif len(vec) == 3:
            # Cartesian fallback → approximate loc (position only, no orientation)
            ch["loc"][:3] = np.asarray(vec, dtype=float)


def _set_annotations(raw: Any, extra: dict[str, Any] | None) -> None:
    anns = (extra or {}).get("annotations") or []
    if not anns:
        return
    import mne

    onsets = [float(a.get("onset_s") or 0.0) for a in anns]
    durations = [float(a.get("duration_s") or 0.0) for a in anns]
    desc = [str(a.get("text") or "annotation") for a in anns]
    raw.set_annotations(mne.Annotations(onsets, durations, desc))


def _sidecar(
    rec: Any, out: Path, ops: list[dict[str, Any]] | None, extra: dict[str, Any] | None
) -> dict[str, Any]:
    meta = rec.metadata or {}
    sidecar = {
        "schema": "obrian.derivative/1",
        "format": "fif",
        "sampling_rate": rec.sampling_rate,
        "modality": rec.modality,
        "channel_names": rec.channel_names,
        "channel_units": rec.channel_units,
        "channel_types": list(rec.channel_types) if rec.channel_types else None,
        "units": rec.units,
        "operations": [o.get("op") for o in meta.get("operations", [])],
        "provenance": build_provenance(
            source_path=getattr(rec, "source_path", None),
            output_path=out,
            output_format="fif+mne",
            method="obrian-desktop workbench",
            params={"ops": ops or []},
            source_kind=str(getattr(rec, "source_format", "") or rec.modality or ""),
        ),
    }
    if extra:
        sidecar.update(
            {k: v for k, v in extra.items() if k != "annotations" and v not in (None, [], "")}
        )
    return {k: v for k, v in sidecar.items() if v not in (None, [], "")}
