"""Coverage-gap batch 9 — studio _render + operations handoff."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


def _fake_visualize(ok=True, figures=None, error=None):
    def visualize(path, sdk):
        if not ok:
            return {"ok": False, "error": error or "nope"}
        return {"ok": True, "figures": list(figures or [])}

    return visualize


class TestStudioRender:
    def test_render_without_compare(self, monkeypatch):
        import obrian_desktop.core.viz as viz

        monkeypatch.setattr(viz, "visualize", _fake_visualize(figures=[{"title": "raw"}]))
        from obrian_desktop.controllers.studio.session import _render

        rep = _render("/x/sig.npy", sdk=None)
        assert rep["ok"] is True
        assert len(rep["figures"]) == 1
        assert "compare" not in rep

    def test_render_with_compare_merges_figures(self, monkeypatch, tmp_path):
        import obrian_desktop.core.viz as viz

        monkeypatch.setattr(viz, "visualize", _fake_visualize(figures=[{"title": "fig"}]))
        other = tmp_path / "other.npy"
        other.write_bytes(b"x")
        from obrian_desktop.controllers.studio.session import _render

        rep = _render("/x/sig.npy", sdk=None, compare=str(other))
        assert rep["compare"] == "other.npy"
        assert len(rep["figures"]) == 2
        assert rep["figures"][1]["title"].startswith("B · ")

    def test_render_compare_failure_reported(self, monkeypatch, tmp_path):
        import obrian_desktop.core.viz as viz

        calls = []

        def visualize(path, sdk):
            calls.append(path)
            if len(calls) == 1:
                return {"ok": True, "figures": [{"title": "main"}]}
            return {"ok": False, "error": "cannot render"}

        monkeypatch.setattr(viz, "visualize", visualize)
        other = tmp_path / "other.npy"
        other.write_bytes(b"x")
        from obrian_desktop.controllers.studio.session import _render

        rep = _render("/x/sig.npy", sdk=None, compare=str(other))
        assert rep["compare_error"] == "cannot render"

    def test_render_compare_exception_captured(self, monkeypatch, tmp_path):
        import obrian_desktop.core.viz as viz

        calls = []

        def visualize(path, sdk):
            calls.append(path)
            if len(calls) == 1:
                return {"ok": True, "figures": []}
            raise RuntimeError("boom")

        monkeypatch.setattr(viz, "visualize", visualize)
        other = tmp_path / "other.npy"
        other.write_bytes(b"x")
        from obrian_desktop.controllers.studio.session import _render

        rep = _render("/x/sig.npy", sdk=None, compare=str(other))
        assert "RuntimeError" in rep["compare_error"]


class TestOperationsHandoff:
    def _ctrl(self, ctx):
        from obrian_desktop.controllers.recordings.operations import OperationsController

        emitted = []

        class Sig:
            def emit(self, *a):
                emitted.append(a)

        session = SimpleNamespace(current=None, errorOccurred=Sig(), notify=lambda: None)
        router = SimpleNamespace(submit=lambda *a, **k: None, handle=lambda *a, **k: None)
        ctrl = OperationsController(ctx, session, router, detail=None)
        return ctrl, emitted, session

    def test_use_in_experiment_noop_without_selection(self, ctx, qapp):
        ctrl, emitted, session = self._ctrl(ctx)
        ctrl.useInExperiment()
        assert emitted == []

    def test_use_in_experiment_navigates(self, ctx, qapp, state, tmp_path):
        ctrl, emitted, session = self._ctrl(ctx)
        f = tmp_path / "r.npy"
        np.save(f, np.zeros((2, 10)))
        entry = state.add_recording(f, modality="eeg")
        session.current = entry
        navigated = []
        ctx.navigate = lambda page: navigated.append(page)
        opened = []
        ctl = SimpleNamespace(
            openWizard=lambda: opened.append(1),
            setWizardRec=lambda rid: opened.append(rid),
        )
        ctx.ctl_experiments = ctl
        ctrl.useInExperiment()
        assert opened and opened[0] == 1
        assert entry.id in opened
        assert "experiments" in navigated


class TestBatchItemHelpers:
    def test_start_finish_skip_cycle(self):
        from obrian_desktop.core.batch import (
            ITEM_COMPLETED,
            ITEM_FAILED,
            ITEM_SKIPPED,
            finish_item,
            new_item,
            skip_item,
            start_item,
        )

        item = new_item("e1", "rec.npy")
        start_item(item)
        assert item["status"] == ITEM_COMPLETED  # optimistic default
        finish_item(item, ok=True, output="/out.npy", warnings=["w1"])
        assert item["output"] == "/out.npy"
        assert "w1" in item["warnings"]
        item2 = new_item("e2", "bad.npy")
        finish_item(item2, ok=False, error="boom")
        assert item2["status"] == ITEM_FAILED
        assert item2["error"] == "boom"
        item3 = new_item("e3", "skip.npy")
        skip_item(item3, "incompatible")
        assert item3["status"] == ITEM_SKIPPED
        assert item3["retry_eligible"] is False

    def test_summarize_statuses(self):
        from obrian_desktop.core.batch import (
            finish_item,
            new_item,
            skip_item,
            summarize,
        )

        ok = new_item("a", "a")
        finish_item(ok, ok=True)
        bad = new_item("b", "b")
        finish_item(bad, ok=False, error="x")
        skipped = new_item("c", "c")
        skip_item(skipped, "no")
        pending = new_item("d", "d")

        s = summarize([ok])
        assert s["status"] == "succeeded"
        s = summarize([ok, bad])
        assert s["status"] == "partially_succeeded"
        s = summarize([bad])
        assert s["status"] == "failed"
        s = summarize([ok, pending], cancelled=True)
        assert s["status"] == "cancelled"
