"""Tests for research projects — state ops, manifest export, controller."""

from __future__ import annotations

import json
from pathlib import Path

from obrian_desktop.controllers.projects import ProjectsController
from obrian_desktop.core.project_export import build_manifest, slugify, write_manifest
from obrian_desktop.core.state import DesktopState


def _seed(state: DesktopState, tmp_path: Path):
    f = tmp_path / "eeg.npy"
    f.write_bytes(b"\x00")
    rec = state.add_recording(f, modality="eeg")
    ds = state.add_dataset(tmp_path / "bids_root", name="BIDS demo", kind="bids")
    run_id = state.save_benchmark_run(
        status="ok",
        label="sweep-1",
        config={"warmup": 1},
        recording={"name": "eeg.npy"},
        fingerprint="abc",
        summary=[{"model": "m1"}],
        detail={"m1": {}},
        warnings=[],
    )
    return rec, ds, run_id


# -- state ops ---------------------------------------------------------------


def test_project_crud(state):
    pid = state.create_project("Alpha", "first study")
    p = state.project(pid)
    assert p["name"] == "Alpha" and p["description"] == "first study"
    assert state.update_project(pid, notes="log line")
    assert state.project(pid)["notes"] == "log line"
    assert state.update_project(pid, name="Beta")
    assert state.project(pid)["name"] == "Beta"
    assert state.projects()[0]["id"] == pid
    assert state.delete_project(pid)
    assert state.project(pid) is None


def test_project_items_roundtrip(state, tmp_path):
    rec, ds, run_id = _seed(state, tmp_path)
    pid = state.create_project("P")
    assert state.add_project_item(pid, "recording", rec.id)
    assert state.add_project_item(pid, "dataset", ds.id, note="main cohort")
    assert state.add_project_item(pid, "benchmark_run", run_id)
    # idempotent
    assert not state.add_project_item(pid, "recording", rec.id)
    assert not state.add_project_item(pid, "bogus", "x")
    items = state.project_items(pid)
    assert [i["kind"] for i in items] == ["recording", "dataset", "benchmark_run"]
    assert items[1]["note"] == "main cohort"
    assert state.project_has_item(pid, "dataset", ds.id)
    assert state.update_project_item_note(items[0]["id"], "n1")
    assert state.project_items(pid)[0]["note"] == "n1"
    # cascade on project delete
    assert state.remove_project_item(items[0]["id"])
    state.delete_project(pid)
    assert state.project_items(pid) == []


# -- manifest -----------------------------------------------------------------


def test_manifest_build_and_write(tmp_path):
    manifest = build_manifest(
        {"name": "My Study!", "description": "d", "notes": "n"},
        [
            {
                "kind": "recording",
                "ref_id": "r1",
                "note": "baseline",
                "resolved": {"name": "eeg.npy", "path": "/x/eeg.npy", "exists": True},
            }
        ],
        exported_at=123.0,
    )
    assert manifest["schema"] == "obrian.project/1"
    assert manifest["exported_at"] == 123.0
    assert manifest["items"][0]["path"] == "/x/eeg.npy"
    assert manifest["items"][0]["note"] == "baseline"

    assert slugify("My Study!") == "My-Study"
    assert slugify("  ") == "project"
    out = write_manifest(manifest, tmp_path)
    assert out.name == "My-Study.project.json"
    payload = json.loads(out.read_text())
    assert payload["name"] == "My Study!"


# -- controller ---------------------------------------------------------------


def _ctl(ctx) -> ProjectsController:
    return ProjectsController(ctx)


def test_controller_project_flow(ctx, state, tmp_path):
    rec, ds, run_id = _seed(state, tmp_path)
    ctl = _ctl(ctx)
    ctl.refresh()
    assert ctl.projects == []

    ctl.createProject("Study A", "desc")
    assert ctl.hasSelection and ctl.name == "Study A"
    assert ctl.selectedId

    ctl.addItem("recording", rec.id)
    ctl.addItem("dataset", ds.id)
    ctl.addItem("benchmark_run", run_id)
    ws = ctl.workspace
    assert len(ws) == 3
    kinds = {w["kind"] for w in ws}
    assert kinds == {"recording", "dataset", "benchmark_run"}
    rec_row = next(w for w in ws if w["kind"] == "recording")
    assert rec_row["name"] == "eeg.npy" and rec_row["exists"]
    assert "eeg" in rec_row["subtitle"]
    run_row = next(w for w in ws if w["kind"] == "benchmark_run")
    assert "sweep-1" in run_row["name"]

    # per-item note + removal
    ctl.setItemNote(rec_row["id"], "keep this")
    assert state.project_items(ctl.selectedId)[0]["note"] in ("keep this", "")
    ctl.removeItem(rec_row["id"])
    assert ctl.itemCount == 2

    # save fields
    ctl.saveProject("Study A2", "d2", "notes here")
    assert ctl.name == "Study A2" and ctl.notes == "notes here"

    ctl.deleteProject()
    assert not ctl.hasSelection and ctl.projects == []


def test_controller_missing_refs(ctx, state, tmp_path):
    ctl = _ctl(ctx)
    ctl.createProject("P")
    ctl.addItem("recording", "gone-id")
    row = ctl.workspace[0]
    assert row["name"] == "gone-id" and not row["exists"]
    assert "removed" in row["subtitle"]


def test_controller_picker(ctx, state, tmp_path):
    rec, ds, _ = _seed(state, tmp_path)
    ctl = _ctl(ctx)
    ctl.createProject("P")
    ctl.setPickerKind("recording")
    items = ctl.pickerItems
    assert items and items[0]["id"] == rec.id and not items[0]["added"]
    ctl.addItem("recording", rec.id)
    items = ctl.pickerItems
    assert items[0]["added"]
    ctl.setPickerKind("dataset")
    assert ctl.pickerItems[0]["id"] == ds.id
    ctl.setPickerKind("benchmark_run")
    assert len(ctl.pickerItems) == 1


def test_controller_open_item(ctx, state, tmp_path, monkeypatch):
    from types import SimpleNamespace

    rec, ds, run_id = _seed(state, tmp_path)
    ctl = _ctl(ctx)
    ctl.createProject("P")
    nav = []
    selected = []
    viewed = []
    monkeypatch.setattr(ctx, "navigate", lambda p: nav.append(p))
    ctx.ctl_datasets = SimpleNamespace(selectDataset=lambda i: selected.append(i))
    ctx.ctl_bench = SimpleNamespace(viewRun=lambda i: viewed.append(i))
    ctl.addItem("dataset", ds.id)
    ctl.openItem("dataset", ds.id)
    assert nav == ["datasets"] and selected == [ds.id]
    ctl.addItem("benchmark_run", run_id)
    ctl.openItem("benchmark_run", run_id)
    assert nav[-1] == "bench" and viewed == [run_id]
    ctl.openItem("recording", rec.id)
    assert nav[-1] == "recordings"


def test_controller_handoff(ctx, state, tmp_path, monkeypatch):
    from types import SimpleNamespace

    rec, ds, _ = _seed(state, tmp_path)
    ctl = _ctl(ctx)
    ctl.createProject("P")
    ctl.addItem("recording", rec.id)
    ctl.addItem("dataset", ds.id)  # non-recording → not handed off
    nav = []
    got = {}
    monkeypatch.setattr(ctx, "navigate", lambda p: nav.append(p))
    ctx.ctl_bench = SimpleNamespace(
        setSelectedRecordings=lambda ids: got.__setitem__("bench", list(ids))
    )
    ctx.ctl_experiments = SimpleNamespace(
        setBatchRecordings=lambda ids: got.__setitem__("exp", list(ids))
    )
    ctl.handoff("bench")
    assert nav == ["bench"] and got["bench"] == [rec.id]
    ctl.handoff("experiments")
    assert nav[-1] == "experiments" and got["exp"] == [rec.id]
    ctl.handoff("bogus")  # unknown target → no-op
    assert len(nav) == 2


def test_controller_export(ctx, state, tmp_path):
    rec, _, _ = _seed(state, tmp_path)
    ctl = _ctl(ctx)
    ctl.createProject("Export Me", "d")
    ctl.addItem("recording", rec.id)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    exported = []
    ctl.projectExported.connect(lambda p: exported.append(p))
    ctl.exportProject(str(out_dir))
    assert len(exported) == 1
    payload = json.loads(Path(exported[0]).read_text())
    assert payload["name"] == "Export Me"
    assert payload["items"][0]["kind"] == "recording"
    assert payload["items"][0]["exists"] is True
    assert payload["items"][0]["path"].endswith("eeg.npy")
