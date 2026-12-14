"""Per-file structural checks used by ``validate_dataset``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from obrian_desktop.core.bids import entities as ent
from obrian_desktop.core.bids import sidecars

CHANNELS_REQUIRED = {"name", "type", "status"}
EVENTS_REQUIRED = {"onset", "duration", "trial_type"}
ELECTRODES_REQUIRED = {"name", "x", "y", "z"}


def entities_order(rel: Path, cls: dict[str, Any], out: list) -> None:
    name = rel.name
    suffix = ent.file_suffix(name)
    stem = name[: -len(suffix)] if suffix else name
    order_idx = [
        ent.ENTITY_ORDER.index(m.group(1).split("-", 1)[0])
        for m in ent.ENTITY_TOKEN_RE.finditer(stem)
        if m.group(1).split("-", 1)[0] in ent.KNOWN_ENTITIES
    ]
    if order_idx != sorted(order_idx):
        out.append(
            {
                "severity": "warning",
                "path": str(rel),
                "field": "entities",
                "message": "BIDS entities are out of order in the filename.",
                "suggestion": "Order must be: sub, ses, task, acq, …, run, reconstruction.",
            }
        )


def format_support(rel: Path, cls: dict[str, Any], out: list) -> None:
    if not cls["inspectable"]:
        out.append(
            {
                "severity": "warning",
                "path": str(rel),
                "field": "format",
                "message": (
                    f"Suffix '{ent.file_suffix(rel.name)}' is recognised "
                    "but not inspectable by OBrian."
                ),
                "suggestion": "",
            }
        )


def sidecar_columns(
    f: Path, rel: Path, cls: dict[str, Any], electrodes_seen: set[Path], out: list
) -> None:
    stems = sidecars.sidecar_stems(f)
    for suffix, required, label in (
        ("_channels.tsv", CHANNELS_REQUIRED, "channels.tsv"),
        ("_events.tsv", EVENTS_REQUIRED, "events.tsv"),
    ):
        side = next(
            (f.with_name(stem + suffix) for stem in stems if f.with_name(stem + suffix).is_file()),
            None,
        )
        if side is None:
            continue
        rows = sidecars.read_tsv(side, max_rows=5)
        if not rows:
            continue
        for col in sorted(required - set(rows[0].keys())):
            out.append(
                {
                    "severity": "warning",
                    "path": str(side),
                    "field": col,
                    "message": f"{label} is missing recommended column '{col}'.",
                    "suggestion": "",
                }
            )
    if cls["modality"] == "ieeg" and not electrodes_seen:
        for elec in f.parent.rglob("electrodes.tsv"):
            electrodes_seen.add(elec)
            rows = sidecars.read_tsv(elec, max_rows=5)
            if rows:
                for col in sorted(ELECTRODES_REQUIRED - set(rows[0].keys())):
                    out.append(
                        {
                            "severity": "warning",
                            "path": str(elec),
                            "field": col,
                            "message": f"electrodes.tsv is missing required column '{col}'.",
                            "suggestion": "",
                        }
                    )
            break
