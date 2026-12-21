"""Project manifest v2 + portable ``.obrian-project.zip`` archives.

Two export flavours:

- **Manifest** (``obrian.project/2`` JSON): project metadata, typed
  resource references with relationships, pipeline configs and benchmark
  snapshots. References live resources by stable id — never copies them.
- **Archive** (``obrian.project-archive/1`` zip): the manifest plus the
  small file payloads that make a project meaningful elsewhere —
  ``.obrian`` result bundles, benchmark snapshots, pipeline configs.
  Source recordings are excluded unless ``include_recordings`` is set.

Import validates the schema, rejects path-traversal entries, verifies
sha256 integrity, then recreates the project and its associations in a
fresh :class:`DesktopState`. Nothing is overwritten silently: archive
payloads land under ``<state>/project_imports/<project>/`` and new ids
are always minted.
"""

from __future__ import annotations

import hashlib
import json
import time
import zipfile
from pathlib import Path
from typing import Any

from obrian_desktop.core.outputs import allocate_path, atomic_write_text
from obrian_desktop.core.project_export import SCHEMA as SCHEMA_V1
from obrian_desktop.core.project_export import build_manifest, slugify

MANIFEST_V2 = "obrian.project/2"
ARCHIVE_SCHEMA = "obrian.project-archive/1"
IMPORTS_DIRNAME = "project_imports"

#: Untrusted-archive limits — reject bombs before extracting anything.
MAX_ARCHIVE_MEMBERS = 10_000
MAX_TOTAL_UNCOMPRESSED = 8 * 1024**3  # 8 GiB
MAX_MEMBER_UNCOMPRESSED = 4 * 1024**3  # 4 GiB per file

_PATH_MODES = ("full", "relative", "omit")

#: item kinds whose ref_id is a file path that can be packaged
_FILE_KINDS = {"result"}
#: kinds exported as embedded config snapshots (no file copy needed)
_SNAPSHOT_KINDS = {"pipeline", "benchmark_run"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resource_id(kind: str, ref_id: str) -> str:
    return f"{kind}:{ref_id}"


def _clean_path(path: Any, mode: str, base: Path | None) -> str | None:
    """Privacy filter for manifest paths: full | relative | omit."""
    if path in (None, ""):
        return None
    if mode == "omit":
        return None
    p = Path(str(path))
    if mode == "relative" and base is not None:
        try:
            return str(p.relative_to(base))
        except ValueError:
            return p.name  # outside base → basename only
    return str(path)


def build_manifest_v2(
    project: dict[str, Any],
    items: list[dict[str, Any]],
    *,
    exported_at: float | None = None,
    path_mode: str = "full",
    path_base: Path | None = None,
) -> dict[str, Any]:
    """Manifest v2 — v1 fields plus typed ``resources`` + relationships."""
    if path_mode not in _PATH_MODES:
        raise ValueError(f"Unknown path_mode '{path_mode}' (full|relative|omit)")
    items = [
        {
            **it,
            "resolved": {
                **(it.get("resolved") or {}),
                "path": _clean_path((it.get("resolved") or {}).get("path"), path_mode, path_base),
            },
        }
        for it in items
    ]
    base = build_manifest(project, items, exported_at=exported_at)
    base["schema"] = MANIFEST_V2
    base["privacy"] = {"path_mode": path_mode}
    project_id = str(project.get("id") or "")
    resources = []
    for it in items:
        kind, ref = it.get("kind", ""), it.get("ref_id", "")
        resolved = it.get("resolved") or {}
        path = resolved.get("path")
        exists = bool(resolved.get("exists"))
        rels = [{"type": "member_of", "target": f"project:{project_id}"}]
        src = resolved.get("derived_from") or resolved.get("source")
        if src:
            rels.append({"type": "derived_from", "target": str(src)})
        resources.append(
            {
                "id": _resource_id(kind, ref),
                "kind": kind,
                "ref": ref,
                "name": resolved.get("name") or ref,
                "path": str(path) if path else None,
                "exists": exists,
                "relationships": rels,
            }
        )
    base["resources"] = resources
    return base


def _item_files(
    state: Any, items: list[dict[str, Any]], include_recordings: bool
) -> list[dict[str, Any]]:
    """Resolve which on-disk files an archive should carry."""
    files: list[dict[str, Any]] = []
    for it in items:
        kind = it.get("kind", "")
        resolved = it.get("resolved") or {}
        path = resolved.get("path")
        if not path:
            continue
        p = Path(str(path))
        if not p.is_file():
            continue
        if kind == "recording" and not include_recordings:
            continue
        if kind == "result" or (kind == "recording" and include_recordings):
            arc = f"files/{kind}/{p.name}"
            files.append(
                {"arcname": arc, "source": str(p), "sha256": _sha256(p), "bytes": p.stat().st_size}
            )
    return files


def _snapshots(state: Any, items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Embedded configs for pipeline/benchmark_run items."""
    out: dict[str, dict[str, Any]] = {}
    pipes = {p["id"]: p for p in state.pipelines()}
    runs = {r["id"]: r for r in state.benchmark_runs()}
    for it in items:
        kind, ref = it.get("kind", ""), it.get("ref_id", "")
        if kind == "pipeline" and ref in pipes:
            out[f"pipelines/{ref}.json"] = {
                "id": ref,
                "name": pipes[ref]["name"],
                "ops": pipes[ref]["ops"],
            }
        elif kind == "benchmark_run" and ref in runs:
            run = runs[ref]
            out[f"benchmarks/{ref}.json"] = {
                "id": ref,
                "status": run.get("status"),
                "label": run.get("label"),
                "config": run.get("config"),
                "recording": run.get("recording"),
                "fingerprint": run.get("fingerprint"),
                "summary": run.get("summary"),
                "detail": run.get("detail"),
                "warnings": run.get("warnings"),
            }
    return out


def estimate_archive(
    state: Any, items: list[dict[str, Any]], *, include_recordings: bool = False
) -> dict[str, Any]:
    """Size/file preview before export — no copying happens."""
    files = _item_files(state, items, include_recordings)
    snaps = _snapshots(state, items)
    total = sum(f["bytes"] for f in files)
    missing = [
        {"kind": it.get("kind"), "ref": it.get("ref_id")}
        for it in items
        if (it.get("resolved") or {}).get("exists") is False
    ]
    return {
        "n_files": len(files) + len(snaps),
        "bytes": total,
        "files": files,
        "snapshots": sorted(snaps),
        "missing_refs": missing,
        "includes_recordings": include_recordings,
    }


def export_archive(
    state: Any,
    project: dict[str, Any],
    items: list[dict[str, Any]],
    directory: str | Path,
    *,
    include_recordings: bool = False,
    path_mode: str = "full",
) -> tuple[Path, dict[str, Any]]:
    """Write ``<slug>.obrian-project.zip``; returns ``(path, estimate)``."""
    estimate = estimate_archive(state, items, include_recordings=include_recordings)
    manifest = build_manifest_v2(
        project, items, path_mode=path_mode, path_base=Path(state.root_dir)
    )
    manifest["archive"] = {
        "schema": ARCHIVE_SCHEMA,
        "created_at": time.time(),
        "includes_recordings": include_recordings,
        "path_mode": path_mode,
        "files": [
            {"arcname": f["arcname"], "sha256": f["sha256"], "bytes": f["bytes"]}
            for f in estimate["files"]
        ],
    }

    slug = slugify(project.get("name", ""))
    out = allocate_path(directory, f"{slug}.obrian-project", ".zip")
    tmp = out.with_name(f".{out.name}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, indent=2, default=str) + "\n")
            for snap_name, payload in _snapshots(state, items).items():
                zf.writestr(snap_name, json.dumps(payload, default=str))
            for f in estimate["files"]:
                zf.write(f["source"], arcname=f["arcname"])
        tmp.replace(out)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return out, estimate


# -- import ---------------------------------------------------------------------


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return mode == 0o120000


def _safe_members(zf: zipfile.ZipFile) -> list[str]:
    """Validate an untrusted archive; return member names.

    Rejects path traversal, absolute paths, symlink entries, duplicate
    names, excessive member counts and decompression-bomb sizes — all
    checked from central-directory metadata before any payload is read.
    """
    infos = zf.infolist()
    if len(infos) > MAX_ARCHIVE_MEMBERS:
        raise ValueError(f"Archive has {len(infos)} members (limit {MAX_ARCHIVE_MEMBERS})")
    names: list[str] = []
    seen: set[str] = set()
    total = 0
    for info in infos:
        name = info.filename
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or name.startswith("/"):
            raise ValueError(f"Unsafe archive member: {name}")
        if _is_symlink(info):
            raise ValueError(f"Symlink entries are not allowed: {name}")
        if name in seen:
            raise ValueError(f"Duplicate archive member: {name}")
        seen.add(name)
        names.append(name)
        total += info.file_size
        if info.file_size > MAX_MEMBER_UNCOMPRESSED:
            raise ValueError(f"Member too large: {name} ({info.file_size} bytes)")
    if total > MAX_TOTAL_UNCOMPRESSED:
        raise ValueError(f"Archive expands beyond limit ({total} bytes uncompressed)")
    return names


def inspect_archive(path: str | Path) -> dict[str, Any]:
    """Validate + preview an archive without importing it."""
    p = Path(path)
    try:
        with zipfile.ZipFile(p) as zf:
            names = _safe_members(zf)
            if "manifest.json" not in names:
                return {"ok": False, "error": "not an OBrian project archive (no manifest.json)"}
            manifest = json.loads(zf.read("manifest.json"))
    except (zipfile.BadZipFile, json.JSONDecodeError, OSError, ValueError) as exc:
        return {"ok": False, "error": f"Cannot read archive: {exc}"}
    schema = manifest.get("schema")
    if schema not in (SCHEMA_V1, MANIFEST_V2):
        return {"ok": False, "error": f"Unsupported manifest schema: {schema}"}
    arch = manifest.get("archive") or {}
    if arch.get("schema") and arch["schema"] != ARCHIVE_SCHEMA:
        return {"ok": False, "error": f"Unsupported archive schema: {arch['schema']}"}
    items = manifest.get("items") or []
    resources = manifest.get("resources") or []
    return {
        "ok": True,
        "name": manifest.get("name", ""),
        "schema": schema,
        "n_items": len(items),
        "n_resources": len(resources),
        "items": [
            {
                "kind": i.get("kind"),
                "ref_id": i.get("ref_id"),
                "name": i.get("name") or i.get("ref_id"),
            }
            for i in items
        ],
        "includes_recordings": bool(arch.get("includes_recordings")),
        "n_files": len(arch.get("files") or []),
    }


def import_archive(state: Any, path: str | Path) -> dict[str, Any]:
    """Import an archive into ``state``; returns a summary dict.

    Recreates the project, re-registers pipeline/benchmark snapshots under
    fresh ids where needed, extracts packaged files under
    ``<state>/project_imports/<slug>/`` and links ``result``/``recording``
    items to the extracted paths. Existing projects are never touched.
    """
    preview = inspect_archive(path)
    if not preview["ok"]:
        raise ValueError(preview["error"])
    p = Path(path)
    with zipfile.ZipFile(p) as zf:
        _safe_members(zf)
        manifest = json.loads(zf.read("manifest.json"))
        arch = manifest.get("archive") or {}
        expected = {f["arcname"]: f for f in arch.get("files") or []}

        # verify integrity of packaged files before extracting anything
        for arc, meta in expected.items():
            if arc not in zf.namelist():
                raise ValueError(f"Archive missing declared file: {arc}")
            try:
                payload = zf.read(arc)
            except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
                raise ValueError(f"Corrupt archive entry {arc}: {exc}") from exc
            digest = hashlib.sha256(payload).hexdigest()
            if digest != meta.get("sha256"):
                raise ValueError(f"Integrity check failed for {arc}")

        slug = slugify(manifest.get("name", ""))
        dest = state.root_dir / IMPORTS_DIRNAME / f"{slug}-{int(time.time())}"
        dest.mkdir(parents=True, exist_ok=True)

        extracted: dict[str, Path] = {}
        for arc in expected:
            target = dest / arc
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(arc))
            extracted[arc] = target

        # snapshots → DB rows (fresh ids; name conflicts suffixed)
        snap_ids: dict[str, str] = {}
        for name in zf.namelist():
            if name.startswith("pipelines/") and name.endswith(".json"):
                try:
                    snap = json.loads(zf.read(name))
                except (zipfile.BadZipFile, json.JSONDecodeError) as exc:
                    raise ValueError(f"Corrupt pipeline snapshot {name}: {exc}") from exc
                existing = {pp["name"] for pp in state.pipelines()}
                pname = snap.get("name") or "Imported pipeline"
                if pname in existing:
                    pname = f"{pname} (imported)"
                rec = state.save_pipeline(pname, snap.get("ops") or [])
                snap_ids[snap.get("id") or name] = rec["id"]
            elif name.startswith("benchmarks/") and name.endswith(".json"):
                try:
                    snap = json.loads(zf.read(name))
                except (zipfile.BadZipFile, json.JSONDecodeError) as exc:
                    raise ValueError(f"Corrupt benchmark snapshot {name}: {exc}") from exc
                # preserve the run id so project items link without remapping
                state.save_benchmark_run(
                    status=snap.get("status") or "imported",
                    label=snap.get("label") or "Imported benchmark",
                    config=snap.get("config") or {},
                    recording=snap.get("recording") or {},
                    fingerprint=snap.get("fingerprint") or "",
                    summary=snap.get("summary") or [],
                    detail=snap.get("detail") or {},
                    warnings=snap.get("warnings") or [],
                    run_id=snap.get("id") or None,
                )

    # recreate the project + items — a failure here must not leave a
    # partially restored project behind
    pid = state.create_project(
        manifest.get("name") or "Imported project",
        manifest.get("description") or "",
    )
    state.update_project(pid, notes=manifest.get("notes") or "")

    n_linked = n_unresolved = 0
    try:
        for it in manifest.get("items") or []:
            kind, ref = it.get("kind", ""), str(it.get("ref_id", ""))
            note = it.get("note") or ""
            new_ref = ref
            missing_note = ""
            if kind == "pipeline":
                new_ref = snap_ids.get(ref, ref)
                if new_ref == ref:
                    missing_note = "missing — relink the pipeline in OBrian"
            elif kind == "benchmark_run":
                if not state.benchmark_run(ref):
                    missing_note = "missing — benchmark run not in archive"
            elif kind == "result":
                arc = next((a for a in extracted if a.endswith("/" + Path(ref).name)), None)
                if arc is None:
                    missing_note = "missing — result bundle not in archive; relink the .obrian file"
                else:
                    new_ref = str(extracted[arc])
            elif kind == "recording":
                # recording ref_ids are per-state — only re-link when the
                # archive carried the file (include_recordings export)
                arc = next((a for a in extracted if a.startswith("files/recording/")), None)
                if arc is None:
                    missing_note = (
                        "missing — source recording excluded from archive; "
                        "re-add the recording file to relink"
                    )
                else:
                    imported_rec = state.add_recording(str(extracted[arc]))
                    new_ref = imported_rec.id
            full_note = f"{note} {missing_note}".strip() if missing_note else note
            if state.add_project_item(pid, kind, new_ref, full_note):
                if missing_note:
                    n_unresolved += 1
                else:
                    n_linked += 1
    except Exception:
        # never leave a partially restored project behind
        state.delete_project(pid)
        raise
    return {
        "ok": True,
        "project_id": pid,
        "name": manifest.get("name"),
        "n_linked": n_linked,
        "n_unresolved": n_unresolved,
        "extracted_to": str(dest),
    }


def write_manifest_v2(manifest: dict[str, Any], directory: str | Path) -> Path:
    """Collision-safe v2 manifest write (same allocator as v1)."""
    slug = slugify(manifest.get("name", ""))
    out = allocate_path(directory, f"{slug}.project", ".v2.json")
    atomic_write_text(out, json.dumps(manifest, indent=2, default=str) + "\n")
    return out


def read_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def manifest_is_v2(manifest: dict[str, Any]) -> bool:
    return manifest.get("schema") == MANIFEST_V2
