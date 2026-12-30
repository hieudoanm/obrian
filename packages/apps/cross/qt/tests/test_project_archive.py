"""Project manifest v2 + portable archive export/import."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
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
    # recording item can't re-link without its file → preserved as missing
    assert result["ok"] and result["n_linked"] == 3 and result["n_unresolved"] == 1
    imported = state2.project(result["project_id"])
    assert imported["name"] == "Portable" and imported["description"] == "notes here"
    items2 = state2.project_items(result["project_id"])
    kinds = [i["kind"] for i in items2]
    assert sorted(kinds) == ["benchmark_run", "pipeline", "recording", "result"]
    rec_item = next(i for i in items2 if i["kind"] == "recording")
    assert "missing" in rec_item["note"] and "relink" in rec_item["note"]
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


# -- A5: archive security --------------------------------------------------------


def _zip_with(tmp_path, members: dict[str, bytes], name="evil.obrian-project.zip"):
    p = tmp_path / name
    with zipfile.ZipFile(p, "w") as zf:
        for arc, data in members.items():
            zf.writestr(arc, data)
    return p


def _manifest_bytes(**over):
    m = {
        "schema": "obrian.project/2",
        "name": "Evil",
        "archive": {"schema": "obrian.project-archive/1", "files": []},
        "items": [],
        "resources": [],
    }
    m.update(over)
    return json.dumps(m).encode()


def test_import_rejects_path_traversal(state, tmp_path):
    p = _zip_with(tmp_path, {"manifest.json": _manifest_bytes(), "../escape.txt": b"x"})
    with pytest.raises(ValueError, match="Unsafe archive member"):
        import_archive(state, p)
    assert state.projects() == []


def test_import_rejects_absolute_path(state, tmp_path):
    p = _zip_with(tmp_path, {"manifest.json": _manifest_bytes(), "/tmp/abs.txt": b"x"})
    with pytest.raises(ValueError, match="Unsafe archive member"):
        import_archive(state, p)


def test_import_rejects_duplicate_members(state, tmp_path):
    p = tmp_path / "dup.obrian-project.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("manifest.json", _manifest_bytes())
        zf.writestr("files/result/a.txt", b"1")
        zf.writestr("files/result/a.txt", b"2")
    with pytest.raises(ValueError, match="Duplicate archive member"):
        import_archive(state, p)


def test_import_rejects_symlink_entry(state, tmp_path):
    p = tmp_path / "link.obrian-project.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("manifest.json", _manifest_bytes())
        info = zipfile.ZipInfo("files/result/link")
        info.external_attr = (0o120777 << 16) | 0o120000
        zf.writestr(info, b"/etc/passwd")
    with pytest.raises(ValueError, match="Symlink"):
        import_archive(state, p)


def test_import_rejects_oversized_member(state, tmp_path, monkeypatch):
    import obrian_desktop.core.project_archive as pa

    monkeypatch.setattr(pa, "MAX_MEMBER_UNCOMPRESSED", 10)
    p = _zip_with(tmp_path, {"manifest.json": _manifest_bytes(), "big.bin": b"x" * 100})
    with pytest.raises(ValueError, match="too large"):
        import_archive(state, p)


def test_import_rejects_too_many_members(state, tmp_path, monkeypatch):
    import obrian_desktop.core.project_archive as pa

    monkeypatch.setattr(pa, "MAX_ARCHIVE_MEMBERS", 3)
    members = {"manifest.json": _manifest_bytes()}
    members.update({f"f{i}.txt": b"x" for i in range(5)})
    p = _zip_with(tmp_path, members)
    with pytest.raises(ValueError, match="members"):
        import_archive(state, p)


def test_import_rejects_bad_hash(state, tmp_path):
    arc = "files/result/res.obrian"
    manifest = _manifest_bytes(
        archive={
            "schema": "obrian.project-archive/1",
            "files": [{"arcname": arc, "sha256": "0" * 64, "bytes": 3}],
        }
    )
    p = _zip_with(tmp_path, {"manifest.json": manifest, arc: b"abc"})
    with pytest.raises(ValueError, match="Integrity check failed"):
        import_archive(state, p)
    # nothing committed
    assert state.projects() == []


def test_import_rejects_unsupported_schema(state, tmp_path):
    p = _zip_with(tmp_path, {"manifest.json": json.dumps({"schema": "obrian.project/99"}).encode()})
    with pytest.raises(ValueError, match="Unsupported manifest schema"):
        import_archive(state, p)


def test_import_rejects_malformed_manifest(state, tmp_path):
    p = _zip_with(tmp_path, {"manifest.json": b"{not json"})
    with pytest.raises(ValueError):
        import_archive(state, p)


def test_import_no_partial_project_on_item_failure(state, tmp_path, monkeypatch):
    pid = state.create_project("Src")
    project = state.project(pid)
    items = _items(state, tmp_path)
    out_dir = tmp_path / "exp"
    out_dir.mkdir()
    path, _ = export_archive(state, project, items, out_dir)

    calls = {"n": 0}
    real_add = DesktopState.add_project_item

    def flaky(self_, *a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("db exploded")
        return real_add(self_, *a, **kw)

    state2 = DesktopState(path=tmp_path / "s2" / "state.json")
    monkeypatch.setattr(DesktopState, "add_project_item", flaky)
    with pytest.raises(RuntimeError):
        import_archive(state2, path)
    assert state2.projects() == []


def test_roundtrip_preserves_notes_relationships_fresh_ids(state, tmp_path):
    pid = state.create_project("RT", "desc")
    state.update_project(pid, notes="my notes")
    project = state.project(pid)
    items = _items(state, tmp_path)
    out_dir = tmp_path / "exp"
    out_dir.mkdir()
    path, _ = export_archive(state, project, items, out_dir)

    state2 = DesktopState(path=tmp_path / "s3" / "state.json")
    # pre-existing project must not be overwritten
    state2.create_project("Existing")
    result = import_archive(state2, path)
    assert state2.project(result["project_id"])["notes"] == "my notes"
    assert {p["name"] for p in state2.projects()} == {"Existing", "RT"}
    # pipeline got a fresh id (not the source id)
    src_pipe = next(i for i in items if i["kind"] == "pipeline")
    new_pipe_item = next(
        i for i in state2.project_items(result["project_id"]) if i["kind"] == "pipeline"
    )
    assert new_pipe_item["ref_id"] != src_pipe["ref_id"]
    assert new_pipe_item["note"] == ""


def test_privacy_path_modes(state, tmp_path):
    pid = state.create_project("Priv")
    project = state.project(pid)
    items = _items(state, tmp_path)
    out_dir = tmp_path / "exp"
    out_dir.mkdir()

    # relative: paths inside state root stay relative, outside → basename
    path, _ = export_archive(state, project, items, out_dir, path_mode="relative")
    with zipfile.ZipFile(path) as zf:
        manifest = json.loads(zf.read("manifest.json"))
    res = next(r for r in manifest["resources"] if r["kind"] == "result")
    assert res["path"] is not None and not Path(res["path"]).is_absolute()
    assert manifest["privacy"]["path_mode"] == "relative"

    # omit: no absolute paths anywhere in resources
    path2, _ = export_archive(state, project, items, out_dir, path_mode="omit")
    with zipfile.ZipFile(path2) as zf:
        manifest2 = json.loads(zf.read("manifest.json"))
    for r in manifest2["resources"]:
        assert r["path"] is None

    # invalid mode rejected
    with pytest.raises(ValueError, match="path_mode"):
        export_archive(state, project, items, out_dir, path_mode="bogus")


class TestProjectArchive:
    def _seed_project(self, state, tmp_path):
        rec_file = tmp_path / "rec.npy"
        np.save(rec_file, np.zeros((2, 100)))
        entry = state.add_recording(rec_file, modality="eeg")
        pid = state.create_project("Arch", "archive test")
        state.add_project_item(pid, "recording", entry.id)
        project = state.project(pid)
        items = state.project_items(pid)
        return project, items

    def test_export_inspect_import_roundtrip(self, state, tmp_path):
        from obrian_desktop.core.project_archive import (
            export_archive,
            import_archive,
            inspect_archive,
        )

        project, items = self._seed_project(state, tmp_path)
        outdir = tmp_path / "out"
        outdir.mkdir()
        archive_path, estimate = export_archive(state, project, items, outdir)
        assert archive_path.is_file()
        assert estimate["bytes"] >= 0
        # inspect before import
        info = inspect_archive(archive_path)
        assert info["ok"] is True
        # import into a fresh state
        from obrian_desktop.core.state import DesktopState

        fresh = DesktopState(path=tmp_path / "fresh_home" / "state.json")
        result = import_archive(fresh, archive_path)
        assert isinstance(result, dict)
        names = [p["name"] for p in fresh.projects()]
        assert "Arch" in names

    def test_inspect_rejects_garbage(self, tmp_path):
        from obrian_desktop.core.project_archive import inspect_archive

        bad = tmp_path / "bad.zip"
        bad.write_bytes(b"not a zip")
        out = inspect_archive(bad)
        assert out["ok"] is False

    def test_inspect_rejects_missing_manifest(self, tmp_path):
        from obrian_desktop.core.project_archive import inspect_archive

        z = tmp_path / "nomanifest.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("x.txt", "x")
        out = inspect_archive(z)
        assert out["ok"] is False

    def test_safe_members_blocks_zipslip(self, tmp_path):
        from obrian_desktop.core.project_archive import _safe_members

        z = tmp_path / "evil.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("ok.txt", "fine")
            zf.writestr("../escape.txt", "evil")
        with zipfile.ZipFile(z) as zf:
            with pytest.raises(ValueError, match="Unsafe"):
                _safe_members(zf)

    def test_safe_members_blocks_absolute(self, tmp_path):
        from obrian_desktop.core.project_archive import _safe_members

        z = tmp_path / "abs.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("/etc/passwd", "evil")
        with zipfile.ZipFile(z) as zf:
            with pytest.raises(ValueError):
                _safe_members(zf)

    def test_estimate_archive(self, state, tmp_path):
        from obrian_desktop.core.project_archive import estimate_archive

        project, items = self._seed_project(state, tmp_path)
        est = estimate_archive(state, items)
        assert est["bytes"] >= 0
        assert isinstance(est["missing_refs"], list)
