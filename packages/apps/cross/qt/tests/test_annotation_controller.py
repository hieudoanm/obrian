"""Annotation controller slots — validation, persistence, signals."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


def _ctrl(ctx, _qapp):
    from obrian_desktop.controllers.recordings.annotations import AnnotationController

    emitted = []

    class Sig:
        def emit(self, *a):
            emitted.append(("sig", *a))

    session = SimpleNamespace(current=None, inspect={}, file_events=[], errorOccurred=Sig())
    ctrl = AnnotationController(ctx, session)
    return ctrl, emitted, session


@pytest.fixture()
def rec(state, tmp_path):
    f = tmp_path / "r.npy"
    np.save(f, np.zeros((2, 400)))
    return state.add_recording(f, modality="eeg")


class TestAnnotationSlots:
    def test_add_requires_selection(self, ctx, qapp):
        ctrl, emitted, session = _ctrl(ctx, qapp)
        ctrl.addAnnotation(0.0, 1.0, "x")
        ctrl.updateAnnotation("a", 0.0, 1.0, "x")
        ctrl.deleteAnnotation("a")
        assert emitted == []

    def test_add_rejects_empty_text(self, ctx, rec, qapp):
        ctrl, emitted, session = _ctrl(ctx, qapp)
        session.current = rec
        ctrl.addAnnotation(0.0, 1.0, "   ")
        assert any("empty" in str(e[-1]) for e in emitted)

    def test_add_rejects_negative_times(self, ctx, rec, qapp):
        ctrl, emitted, session = _ctrl(ctx, qapp)
        session.current = rec
        ctrl.addAnnotation(-1.0, 1.0, "x")
        assert any("≥ 0" in str(e[-1]) for e in emitted)

    def test_add_rejects_beyond_duration(self, ctx, rec, qapp):
        ctrl, emitted, session = _ctrl(ctx, qapp)
        session.current = rec
        session.inspect = {"duration_s": 2.0}
        ctrl.addAnnotation(5.0, 1.0, "x")
        assert any("beyond the recording duration" in str(e[-1]) for e in emitted)

    def test_add_success_logs_and_emits(self, ctx, rec, qapp):
        ctrl, emitted, session = _ctrl(ctx, qapp)
        session.current = rec
        session.inspect = {"duration_s": 100.0}
        ctrl.addAnnotation(0.5, 0.25, "stim")
        anns = ctx.state.annotations_for(rec.id)
        assert len(anns) == 1 and anns[0]["text"] == "stim"

    def test_add_unknown_recording_errors(self, ctx, rec, state, qapp):
        ctrl, emitted, session = _ctrl(ctx, qapp)
        session.current = SimpleNamespace(id="ghost-id", name="ghost", duration_s=0.0)
        ctrl.addAnnotation(0.5, 0.25, "stim")
        assert any("Could not save" in str(e[-1]) for e in emitted)

    def test_update_validation(self, ctx, rec, qapp):
        ctrl, emitted, session = _ctrl(ctx, qapp)
        session.current = rec
        ctrl.updateAnnotation("a", 0.0, 1.0, "")
        assert any("needs text" in str(e[-1]) for e in emitted)

    def test_update_missing_annotation(self, ctx, rec, qapp):
        ctrl, emitted, session = _ctrl(ctx, qapp)
        session.current = rec
        ctrl.updateAnnotation("no-such", 0.0, 1.0, "text")
        assert any("not found" in str(e[-1]) for e in emitted)

    def test_update_success(self, ctx, rec, qapp):
        ctrl, _e, session = _ctrl(ctx, qapp)
        session.current = rec
        ann = ctx.state.add_annotation(rec.id, 0.1, 0.2, "orig")
        ctrl.updateAnnotation(ann["id"], 0.3, 0.4, "new")
        assert ctx.state.annotations_for(rec.id)[0]["text"] == "new"

    def test_delete_missing_annotation(self, ctx, rec, qapp):
        ctrl, emitted, session = _ctrl(ctx, qapp)
        session.current = rec
        ctrl.deleteAnnotation("no-such")
        assert any("not found" in str(e[-1]) for e in emitted)

    def test_delete_success(self, ctx, rec, qapp):
        ctrl, _e, session = _ctrl(ctx, qapp)
        session.current = rec
        ann = ctx.state.add_annotation(rec.id, 0.1, 0.2, "x")
        ctrl.deleteAnnotation(ann["id"])
        assert ctx.state.annotations_for(rec.id) == []

    def test_on_session_changed_emits(self, ctx, qapp):
        ctrl, emitted, session = _ctrl(ctx, qapp)
        fired = []
        ctrl.eventsChanged.connect(lambda: fired.append(1))
        ctrl.on_session_changed()
        assert fired

    def test_duration_prefers_inspect_then_entry(self, ctx, rec, qapp):
        ctrl, _e, session = _ctrl(ctx, qapp)
        session.inspect = {"duration_s": 7.5}
        assert ctrl._duration() == 7.5
        session.inspect = {}
        session.current = SimpleNamespace(duration_s=3.25)
        assert ctrl._duration() == 3.25
        session.current = None
        assert ctrl._duration() == 0.0
