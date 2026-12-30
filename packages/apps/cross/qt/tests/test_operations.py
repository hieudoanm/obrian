"""Recordings operations controller — experiment handoff."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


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
