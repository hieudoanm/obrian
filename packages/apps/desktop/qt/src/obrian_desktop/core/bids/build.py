"""Scan-record construction and aggregation for ``scan_dataset``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from obrian_desktop.core.bids import entities as ent
from obrian_desktop.core.bids import sidecars


def make_record(
    f: Path, rel: Path, parts: tuple[str, ...], cls: dict[str, Any], electrodes: list
) -> dict[str, Any]:
    e = cls["entities"]

    def ent_str(key: str) -> str:
        v = e.get(key, "")
        return f"{key}-{v}" if v else ""

    rec = {
        "path": str(f),
        "name": f.name,
        "rel": str(rel),
        "kind": cls["kind"],
        "role": cls.get("role", ""),
        "modality": cls["modality"],
        "datatype": cls["datatype"],
        "inspectable": cls["inspectable"],
        "subject": ent_str("sub"),
        "session": ent_str("ses"),
        "task": ent_str("task"),
        "acq": ent_str("acq"),
        "run": ent_str("run"),
        "space": ent_str("space"),
        "recording": ent_str("recording"),
        "suffix": ent.file_suffix(f.name),
    }
    if cls["kind"] in {"signal", "volume"}:
        rec.update(sidecars.sidecar_summary(f, electrodes))
    return rec


def dup_check(rec: dict[str, Any], seen: dict[str, str], out: list[str]) -> None:
    """Flag two data files claiming the same entities+datatype+suffix slot."""
    if rec["kind"] == "meta":
        return
    key = "|".join(
        [
            rec["datatype"] or rec["modality"],
            rec["subject"],
            rec["session"],
            rec["task"],
            rec["acq"],
            rec["run"],
            rec["suffix"],
        ]
    )
    prev = seen.get(key)
    if prev is not None and prev != rec["path"]:
        msg = f"Duplicate/conflicting recording slot: {prev} vs {rec['path']}"
        if msg not in out:
            out.append(msg)
    else:
        seen[key] = rec["path"]


def aggregate(records: list[dict[str, Any]], out: dict[str, Any]) -> None:
    subs: set[str] = set()
    ses: set[str] = set()
    tasks: set[str] = set()
    runs: set[str] = set()
    acqs: set[str] = set()
    mods: dict[str, int] = {}
    dts: dict[str, int] = {}
    hierarchy: dict[str, Any] = {}
    for pid in out.get("participants") or []:
        subs.add(pid if pid.startswith("sub-") else f"sub-{pid}")
    for r in records:
        if r["kind"] == "meta":
            continue
        for field, bucket in (
            ("subject", subs),
            ("session", ses),
            ("task", tasks),
            ("run", runs),
            ("acq", acqs),
        ):
            if r[field]:
                bucket.add(r[field])
        mod = r["modality"] or "file"
        mods[mod] = mods.get(mod, 0) + 1
        dt = r["datatype"] or mod
        dts[dt] = dts.get(dt, 0) + 1
        _hier_add(hierarchy, r)
    out.update(
        subjects=sorted(subs),
        sessions=sorted(ses),
        tasks=sorted(tasks),
        runs=sorted(runs),
        acquisitions=sorted(acqs),
        modalities=mods,
        datatypes=dts,
        hierarchy=hierarchy,
    )


def _hier_add(tree: dict[str, Any], r: dict[str, Any]) -> None:
    """subject → session → task → datatype → [relpaths] nesting."""
    sub = r["subject"] or "(none)"
    ses = r["session"] or "(none)"
    task = r["task"] or "(none)"
    dt = r["datatype"] or r["modality"] or "file"
    node = tree.setdefault(sub, {}).setdefault(ses, {}).setdefault(task, {}).setdefault(dt, [])
    node.append(r["rel"])


def bids_meta(root: Path, out: dict[str, Any]) -> None:
    desc = sidecars.dataset_description(root)
    if desc.get("_present"):
        out["is_bids"] = True
        out["bids_version"] = str(desc.get("BIDSVersion", ""))
        if desc.get("Name"):
            out["name"] = str(desc["Name"])
    parts = sidecars.participants(root)
    if parts:
        out["is_bids"] = True
        out["participants"] = [
            row.get("participant_id", "") for row in parts if row.get("participant_id")
        ]


def find_electrodes(root: Path) -> list[dict[str, str]]:
    try:
        for sub in root.rglob("electrodes.tsv"):
            return sidecars.read_tsv(sub)
    except OSError:
        pass
    return []
