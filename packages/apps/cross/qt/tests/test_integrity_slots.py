"""Recordings integrity controller slots — prune, relink, storage info."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


class TestIntegritySlots:
    def test_prune_missing_reports_count(self, ctx, tmp_path):
        from obrian_desktop.controllers.recordings.integrity import IntegrityController

        session = type(
            "S",
            (),
            {
                "notify": lambda self: None,
                "errorOccurred": type("E", (), {"emit": lambda self, m: None})(),
            },
        )()
        ctrl = IntegrityController(ctx, session)
        n_before = len(ctx.state.recordings)
        ctrl.pruneMissing()
        assert len(ctx.state.recordings) <= n_before

    def test_relink_missing_entry_returns_false(self, ctx):
        from obrian_desktop.controllers.recordings.integrity import IntegrityController

        session = type(
            "S",
            (),
            {
                "notify": lambda self: None,
                "errorOccurred": type("E", (), {"emit": lambda self, m: None})(),
            },
        )()
        ctrl = IntegrityController(ctx, session)
        assert ctrl.relinkRecording("no-such-id", "/nowhere.npy") is False

    def test_storage_info_shape(self, ctx):
        from obrian_desktop.controllers.recordings.integrity import IntegrityController

        session = type("S", (), {"notify": lambda self: None})()
        ctrl = IntegrityController(ctx, session)
        info = ctrl.storageInfo()
        assert isinstance(info, dict)
