"""Structural BIDS validation — rule-based checks, NOT the official validator.

Produces findings with severity / path / field / explanation / suggestion.
Statuses: ``valid`` | ``warnings`` | ``invalid`` | ``not_bids`` |
``unavailable``. Honest scope: it checks the structural invariants we can
verify locally (required files, entity ordering, sidecar schemas) and
never claims official BIDS compliance. Validation never modifies files.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from obrian_desktop.core.bids import checks, sidecars
from obrian_desktop.core.bids.classify import classify

_MAX_CHECKED = 2000


def validate_dataset(root: str | Path) -> dict[str, Any]:
    """Run structural checks over a dataset root."""
    p = Path(root).expanduser()
    out: dict[str, Any] = {
        "ok": p.is_dir(),
        "root": str(p),
        "status": "unavailable",
        "checked_at": time.time(),
        "findings": [],
        "n_errors": 0,
        "n_warnings": 0,
        "validator": "obrian-desktop structural (not the official BIDS Validator)",
        "error": "",
    }
    if not p.is_dir():
        out["error"] = f"Not a directory: {p}"
        return out

    desc = sidecars.dataset_description(p)
    is_bids = desc.get("_present") or (p / "participants.tsv").is_file()
    if not is_bids:
        out["status"] = "not_bids"
        out["findings"] = [
            _finding(
                "warning",
                str(p),
                "",
                "No dataset_description.json or participants.tsv — not recognised as BIDS.",
                "Add dataset_description.json to mark this as a BIDS dataset.",
            )
        ]
        return _finish(out)

    findings: list[dict[str, Any]] = []
    _check_description(p, desc, findings)
    _check_participants(p, findings)
    _check_files(p, findings)
    out["findings"] = findings
    return _finish(out)


def _finish(out: dict[str, Any]) -> dict[str, Any]:
    findings = out["findings"]
    out["n_errors"] = sum(1 for f in findings if f["severity"] == "error")
    out["n_warnings"] = sum(1 for f in findings if f["severity"] == "warning")
    if out["status"] == "unavailable":
        out["status"] = (
            "invalid" if out["n_errors"] else "warnings" if out["n_warnings"] else "valid"
        )
    return out


def _finding(sev: str, path: str, field: str, msg: str, suggestion: str = "") -> dict[str, Any]:
    return {
        "severity": sev,
        "path": path,
        "field": field,
        "message": msg,
        "suggestion": suggestion,
    }


def _check_description(root: Path, desc: dict[str, Any], out: list) -> None:
    f = root / "dataset_description.json"
    if not f.is_file():
        out.append(
            _finding(
                "error",
                str(f),
                "dataset_description.json",
                "BIDS datasets require dataset_description.json.",
                "Create it with Name, BIDSVersion and DatasetType fields.",
            )
        )
        return
    try:
        raw = json.loads(f.read_text())
    except (OSError, json.JSONDecodeError) as e:
        out.append(_finding("error", str(f), "", f"Not valid JSON: {e}"))
        return
    for key in ("Name", "BIDSVersion"):
        if not raw.get(key):
            out.append(_finding("warning", str(f), key, f"Missing recommended field '{key}'."))


def _check_participants(root: Path, out: list) -> None:
    f = root / "participants.tsv"
    if not f.is_file():
        return
    rows = sidecars.participants(root)
    if rows and "participant_id" not in rows[0]:
        out.append(_finding("error", str(f), "participant_id", "No 'participant_id' column."))
        return
    listed = {r.get("participant_id", "") for r in rows if r.get("participant_id")}
    on_disk = {d.name for d in root.iterdir() if d.is_dir() and d.name.startswith("sub-")}
    expected = {pid if pid.startswith("sub-") else f"sub-{pid}" for pid in listed}
    for missing in sorted(expected - on_disk):
        out.append(
            _finding(
                "warning",
                str(root / missing),
                "participant_id",
                f"participants.tsv lists {missing} but no such directory exists.",
            )
        )
    for extra in sorted(on_disk - expected):
        out.append(
            _finding(
                "warning",
                str(root / extra),
                "participant_id",
                f"Directory {extra} has data but is not listed in participants.tsv.",
                "Add a row to participants.tsv.",
            )
        )


def _check_files(root: Path, out: list) -> None:
    checked = 0
    electrodes_seen: set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fname in filenames:
            f = Path(dirpath) / fname
            rel = f.relative_to(root)
            cls = classify(f, rel.parts[:-1])
            if cls is None or cls["kind"] == "meta":
                continue
            checked += 1
            if checked > _MAX_CHECKED:
                out.append(
                    _finding(
                        "warning",
                        str(root),
                        "",
                        f"Validation stopped after {_MAX_CHECKED} data files — large dataset.",
                    )
                )
                return
            checks.entities_order(rel, cls, out)
            checks.format_support(rel, cls, out)
            checks.sidecar_columns(f, rel, cls, electrodes_seen, out)
