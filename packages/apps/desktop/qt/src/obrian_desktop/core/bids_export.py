"""BIDS derivative export — EEG/iEEG/MEG recordings as a BIDS dataset tree.

Writes a minimal valid BIDS derivative directory::

    <out>/dataset_description.json
    <out>/participants.tsv
    <out>/sub-<label>[/ses-<label>]/<datatype>/
        <entities>_<datatype>.<ext>          # .edf (eeg/ieeg) or .fif (meg)
        <entities>_<datatype>_channels.tsv
        <entities>_<datatype>_events.tsv     # only when annotations exist
        <entities>_<datatype>_electrodes.tsv # only when positions exist
        <entities>_<datatype>_coordsystem.json
        _obrian_provenance.json

Entities come from ``entities`` or are parsed from the source filename
(``sub-01_ses-02_task-x_run-01``). ``sub`` is required — inventing a
subject id would falsify provenance. fNIRS/fMRI stay unsupported: BIDS-fNIRS
expects concentration data and BIDS-fMRI expects NIfTI volumes, neither of
which this recording contract carries.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from obrian_desktop.core import bids_tables as bt
from obrian_desktop.core.bids.entities import entity_key, parse_entities
from obrian_desktop.core.outputs import atomic_write_text

#: recording modality → BIDS datatype directory
_MODALITY_DATATYPE = {
    "eeg": "eeg",
    "ieeg": "ieeg",
    "seeg": "ieeg",
    "ecog": "ieeg",
    "eeg_ecog": "ieeg",
    "meg": "meg",
}


def can_export_bids(rec: Any) -> bool:
    """True for modalities with a BIDS datatype this exporter supports."""
    return (rec.modality or "").lower() in _MODALITY_DATATYPE


def _resolve_entities(rec: Any, entities: dict[str, str] | None) -> dict[str, str]:
    ents = dict(entities or {})
    if "sub" not in ents:
        src = getattr(rec, "source_path", None)
        if src:
            ents.update({k: v for k, v in parse_entities(Path(src).stem).items() if k not in ents})
    if "sub" not in ents:
        raise ValueError(
            "BIDS export needs a subject entity — rename the source file with "
            "BIDS entities (e.g. sub-01_task-rest_run-01) or pass entities="
            '{"sub": "01", ...}.'
        )
    return ents


def export_bids(
    rec: Any,
    out_dir: str | Path,
    entities: dict[str, str] | None = None,
    *,
    deriv_name: str = "obrian-derivative",
) -> Path:
    """Write ``rec`` as a BIDS derivative tree rooted at ``out_dir``.

    ``out_dir`` must not exist or must be an empty directory. Returns the
    dataset root. Raises ``ValueError`` for unsupported modalities or a
    missing ``sub`` entity.
    """
    from obrian_desktop.core.preprocess import materialise

    modality = (rec.modality or "").lower()
    datatype = _MODALITY_DATATYPE.get(modality)
    if datatype is None:
        raise ValueError(
            f"BIDS export supports eeg/ieeg/seeg/ecog/meg recordings, not '{rec.modality}'."
        )
    rec = materialise(rec)
    ents = _resolve_entities(rec, entities)

    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"BIDS export target {out} exists and is not an empty directory.")

    prefix = entity_key(ents)
    sub_dir = out / f"sub-{ents['sub']}"
    if "ses" in ents:
        sub_dir = sub_dir / f"ses-{ents['ses']}"
    suffix = ".fif" if datatype == "meg" else ".edf"
    data_name = f"{prefix}_{datatype}{suffix}"

    # build in a sibling temp dir, then rename — never half-written trees
    tmp = Path(
        tempfile.mkdtemp(
            prefix=f".{out.name}.tmp-", dir=str(out.parent) if str(out.parent) else "."
        )
    )
    try:
        rel = sub_dir.relative_to(out)
        tdata = tmp / rel / datatype
        tdata.mkdir(parents=True)
        data_path = tdata / data_name

        if datatype == "meg":
            from obrian_desktop.core.mne_export import export_fif

            anns = (rec.metadata or {}).get("annotations") or []
            fif_anns = [{**a, "text": a.get("description")} for a in anns]
            export_fif(rec, data_path, extra={"annotations": fif_anns} if anns else None)
        else:
            bt.write_edf(rec, data_path)

        bt.write_channels_tsv(tdata / f"{prefix}_{datatype}_channels.tsv", rec, datatype)
        anns = (rec.metadata or {}).get("annotations") or []
        if anns:
            bt.write_events_tsv(tdata / f"{prefix}_{datatype}_events.tsv", rec)
        positions = rec.channel_positions or []
        if positions and any(len(p) >= 3 for p in positions):
            bt.write_electrodes(tdata / f"{prefix}_{datatype}_electrodes.tsv", rec)
            atomic_write_text(
                tdata / f"{prefix}_{datatype}_coordsystem.json",
                json.dumps(
                    {
                        "CoordinateSystem": "Other",
                        "Anatomical": "Other",
                        "DetailedDescription": (
                            f"OBrian channel positions (source coord_frame="
                            f"{(rec.metadata or {}).get('coord_frame', 'unspecified')})"
                        ),
                    },
                    indent=2,
                ),
            )
        bt.write_dataset_description(tmp, rec, datatype)
        atomic_write_text(
            tmp / "_obrian_provenance.json",
            json.dumps(
                {
                    "schema": "obrian.derivative/1",
                    "bids_datatype": datatype,
                    "entities": ents,
                    "sampling_rate": rec.sampling_rate,
                    "modality": rec.modality,
                    "n_channels": len(rec.channel_names or []),
                    "source_path": str(getattr(rec, "source_path", "") or ""),
                    "operations": [o.get("op") for o in (rec.metadata or {}).get("operations", [])],
                },
                indent=2,
            ),
        )
        atomic_write_text(
            tmp / "participants.tsv",
            f"participant_id\nsub-{ents['sub']}\n",
        )
        os.rename(tmp, out)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out
