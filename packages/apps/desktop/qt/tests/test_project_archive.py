"""Project manifest v2 + portable archive export/import."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from obrian_desktop.core.project_archive import (
    MANIFEST_V2,
    build_manifest_v2,
    estimate_archive,
    export_archive,
    import_archive,
    inspect_archive,
)
from obrian_desktop.core.state import DesktopState


def _items(state, tmp_path):
    """Seed one of each associable kind; return controller-shaped item rows."""
    rec_file = tmp_path / "eeg.npy"
    rec_file.write_bytes(b"\x00" * 64)
    rec = state.add_recording(rec_file, modality="eeg")
    pipe = state.save_pipeline("preproc", [{"key": "crop", "params": {}}])
    run_id = state.save_benchmark_run(
        status="ok",
        label="sweep",
        config={"c": 1},
        recording={"name": "eeg.npy"},
        fingerprint="f",
        summary=[{"model": "m"}],
        detail={},
        warnings=[],
    )
    bundle = tmp_path / "res.obrian"
    bundle.write_bytes(b"PKfake")
    rows = [
        {
            "kind": "recording",
            "ref_id": rec.id,
            "note": "",
            "resolved": {"name": "eeg.npy", "exists": True, "path": str(rec_file)},
        },
        {
            "kind": "pipeline",
            "ref_id": pipe["id"],
            "note": "",
            "resolved": {"name": "preproc", "exists": True},
        },
        {
            "kind": "benchmark_run",
            "ref_id": run_id,
            "note": "",
            "resolved": {"name": "sweep", "exists": True},
        },
        {
            "kind": "result",
            "ref_id": str(bundle),
            "note": "",
            "resolved": {"name": "res", "exists": True, "path": str(bundle)},
        },
    ]
    return rows


def test_manifest_v2_resources_and_relationships(state, tmp_path):
    pid = state.create_project("Study", "desc")
    project = state.project(pid)
    items = _items(state, tmp_path)
    m = build_manifest_v2(project, items)
    assert m["schema"] == MANIFEST_V2
    assert len(m["resources"]) == 4
    rec_res = next(r for r in m["resources"] if r["kind"] == "recording")
    assert rec_res["id"].startswith("recording:")
    assert {"type": "member_of", "target": f"project:{pid}"} in rec_res["relationships"]


def test_archive_roundtrip(state, tmp_path):
    pid = state.create_project("Portable", "notes here")
    project = state.project(pid)
    items = _items(state, tmp_path)
    out_dir = tmp_path / "exports"
    out_dir.mkdir()

    est = estimate_archive(state, items)
    # recordings excluded by default; result bundle + snapshots included
    assert est["includes_recordings"] is False
    assert not any(f["arcname"].startswith("files/recording") for f in est["files"])
    assert any(f["arcname"].startswith("files/result") for f in est["files"])
    assert "benchmarks/" in " ".join(est["snapshots"]) or est["snapshots"]

    path, _ = export_archive(state, project, items, out_dir)
    assert path.suffix == ".zip" and path.name.startswith("Portable.obrian-project")

    preview = inspect_archive(path)
    assert preview["ok"] and preview["name"] == "Portable"
    assert preview["n_items"] == 4 and preview["schema"] == MANIFEST_V2

    # import into a fresh state
    state2 = DesktopState(path=tmp_path / "other" / "state.json")
    result = import_archive(state2, path)
    # recording item can't re-link without its file → unresolved by design
    assert result["ok"] and result["n_linked"] == 3 and result["n_unresolved"] == 1
    imported = state2.project(result["project_id"])
    assert imported["name"] == "Portable" and imported["description"] == "notes here"
    kinds = [i["kind"] for i in state2.project_items(result["project_id"])]
    assert sorted(kinds) == ["benchmark_run", "pipeline", "result"]
    # pipeline re-registered under a new id but item links to it
    pipe_item = next(
        i for i in state2.project_items(result["project_id"]) if i["kind"] == "pipeline"
    )
    assert any(p["id"] == pipe_item["ref_id"] for p in state2.pipelines())
    # result item points inside the import dir
    res_item = next(i for i in state2.project_items(result["project_id"]) if i["kind"] == "result")
    assert "project_imports" in res_item["ref_id"] and Path(res_item["ref_id"]).is_file()
    # benchmark run preserved its id → direct link
    bench_item = next(
        i for i in state2.project_items(result["project_id"]) if i["kind"] == "benchmark_run"
    )
    assert state2.benchmark_run(bench_item["ref_id"]) is not None


def test_archive_include_recordings(state, tmp_path):
    state.create_project("WithData")
    items = _items(state, tmp_path)
    est = estimate_archive(state, items, include_recordings=True)
    assert any(f["arcname"].startswith("files/recording") for f in est["files"])


def test_archive_rejects_traversal(state, tmp_path):
    bad = tmp_path / "evil.obrian-project.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"schema": MANIFEST_V2, "name": "x", "items": []}))
        zf.writestr("../escape.txt", "owned")
    with pytest.raises(ValueError, match="Unsafe archive member"):
        import_archive(state, bad)


def test_archive_integrity_check(state, tmp_path):
    pid = state.create_project("Tampered")
    project = state.project(pid)
    items = _items(state, tmp_path)
    out_dir = tmp_path / "e2"
    out_dir.mkdir()
    path, _ = export_archive(state, project, items, out_dir)
    # rewrite the zip with a corrupted payload but keep manifest claims
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        blobs = {n: zf.read(n) for n in names}
    arc = next(n for n in names if n.startswith("files/result"))
    blobs[arc] = b"corrupted"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for n, b in blobs.items():
            zf.writestr(n, b)
    with pytest.raises(ValueError, match="Integrity check failed"):
        import_archive(state, path)


def test_inspect_rejects_non_archive(tmp_path):
    p = tmp_path / "notazip.obrian-project.zip"
    p.write_bytes(b"not a zip")
    assert inspect_archive(p)["ok"] is False
