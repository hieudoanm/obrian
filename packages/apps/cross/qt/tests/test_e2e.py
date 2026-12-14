"""End-to-end workflow: import → workbench preprocess → project → export."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from obrian_desktop.controllers.projects import ProjectsController
from obrian_desktop.controllers.workbench import WorkbenchController
from obrian_desktop.core.state import DesktopState
from obrian_desktop.core.store.db import connect, schema_version
from obrian_desktop.core.workers import TaskManager


def _ctx(tmp_path):
    from obrian_desktop.core.context import DesktopContext
    from obrian_desktop.core.sdk import DesktopSDK

    state = DesktopState(path=tmp_path / "state.json")
    tasks = TaskManager()
    return DesktopContext(sdk=DesktopSDK(tasks), state=state, tasks=tasks, window=None)  # type: ignore[arg-type]


def _wait(qapp, pred, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        qapp.processEvents()
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_migrations_applied_and_idempotent(tmp_path):
    conn = connect(tmp_path / "m.db")
    assert schema_version(conn) >= 8
    conn.close()
    conn2 = connect(tmp_path / "m.db")  # re-open → no re-apply, no error
    assert schema_version(conn2) >= 8
    conn2.close()


def test_workbench_to_project_export(tmp_path, qapp):
    ctx = _ctx(tmp_path)
    # 1. import a recording
    p = tmp_path / "eeg.npy"
    np.save(p, (1e-6 * np.random.default_rng(0).standard_normal((4, 512))).astype("float32"))
    (tmp_path / "eeg.npy.json").write_text(json.dumps({"sampling_rate": 256.0, "modality": "eeg"}))
    src = ctx.state.add_recording(p, modality="eeg")

    # 2. run a workbench pipeline → derived recording
    wb = WorkbenchController(ctx)
    wb.refresh()
    wb.selectRecording(src.id)
    wb.addOp("bandpass")
    wb.updateOpParam(0, "low_hz", "1")
    wb.updateOpParam(0, "high_hz", "40")
    wb.run()
    assert _wait(qapp, lambda: not wb.busy)
    assert wb.result["ok"]

    derived = next(r for r in ctx.state.recordings if r.derived_from == src.id)
    assert derived.path.endswith("_preprocessed.npy")
    sidecar = json.loads(Path(derived.path).with_suffix(".npy.json").read_text())
    assert sidecar.get("provenance") or sidecar.get("operations")

    # 3. group source + derivative into a project with notes
    pc = ProjectsController(ctx)
    pc.createProject("E2E study", "integration")
    pc.addItem("recording", src.id)
    pc.addItem("recording", derived.id)
    pc.setItemNote(pc.workspace[0]["id"], "raw")
    pc.saveProject("E2E study", "integration", "findings pending")
    assert pc.itemCount == 2

    # 4. export manifest and verify it round-trips
    out = tmp_path / "export"
    out.mkdir()
    exported = []
    pc.projectExported.connect(exported.append)
    pc.exportProject(str(out))
    assert len(exported) == 1
    manifest = json.loads(Path(exported[0]).read_text())
    assert manifest["schema"] == "obrian.project/2"
    assert manifest["resources"] and all("relationships" in r for r in manifest["resources"])
    assert manifest["name"] == "E2E study"
    assert manifest["notes"] == "findings pending"
    kinds = [i["kind"] for i in manifest["items"]]
    assert kinds == ["recording", "recording"]
    paths = {i.get("path") for i in manifest["items"]}
    assert str(p) in paths and derived.path in paths
    notes = [i["note"] for i in manifest["items"]]
    assert "raw" in notes


def test_same_stem_batch_unique_outputs_and_sources_untouched(tmp_path, qapp):
    """Two recordings named ``rec.npy`` in different dirs → distinct outputs."""
    ctx = _ctx(tmp_path)
    d1, d2 = tmp_path / "sub-01", tmp_path / "sub-02"
    d1.mkdir()
    d2.mkdir()
    originals = []
    for d, seed in ((d1, 1), (d2, 2)):
        p = d / "rec.npy"
        np.save(p, (1e-6 * np.random.default_rng(seed).standard_normal((4, 512))).astype("float32"))
        (d / "rec.npy.json").write_text(json.dumps({"sampling_rate": 256.0, "modality": "eeg"}))
        originals.append(p.read_bytes())
        ctx.state.add_recording(p, modality="eeg")

    wb = WorkbenchController(ctx)
    wb.refresh()
    wb.selectRecording(ctx.state.recordings[0].id)
    wb.addOp("crop")
    wb.updateOpParam(0, "stop_s", "0.4")
    ids = [r.id for r in ctx.state.recordings]
    wb.runBatch(ids)
    assert _wait(qapp, lambda: not wb.busy)
    res = wb.result
    assert res["ok"] and res["batch"] and res["summary"]["completed"] == 2

    outs = [i["output"] for i in res["items"]]
    assert len(set(outs)) == 2, outs
    derived = [r for r in ctx.state.recordings if r.derived_from]
    assert len(derived) == 2
    # sources byte-identical
    assert (d1 / "rec.npy").read_bytes() == originals[0]
    assert (d2 / "rec.npy").read_bytes() == originals[1]
    # batch outcomes persisted for restart inspection
    runs = ctx.state.batch_runs("workbench")
    assert runs and runs[0]["summary"]["completed"] == 2
