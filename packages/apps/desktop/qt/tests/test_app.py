"""Application shell tests — QML engine loads, navigation, controller wiring."""

from __future__ import annotations

import pytest

from obrian_desktop.app import build_engine, make_context
from obrian_desktop.core.state import DesktopState

pytestmark = pytest.mark.usefixtures("obrian_home")


def _engine(qtbot, tmp_path):
    state = DesktopState(path=tmp_path / "state.json")
    ctx = make_context(state)
    engine, controllers = build_engine(ctx)
    return engine, controllers, ctx


def test_qml_shell_loads(qtbot, tmp_path):
    engine, controllers, _ctx = _engine(qtbot, tmp_path)
    assert engine.rootObjects(), "Main.qml failed to load"


def test_navigation_switches_pages(qtbot, tmp_path):
    engine, controllers, _ctx = _engine(qtbot, tmp_path)
    app = controllers["app"]
    for key in ("models", "recordings", "experiments", "settings", "overview"):
        app.navigate(key)
        assert app.currentPage == key


def test_models_controller_lists_registry(qtbot, tmp_path):
    engine, controllers, _ctx = _engine(qtbot, tmp_path)
    models = controllers["modelsCtl"]
    models.refresh()
    assert "60" in models.countText or len(models.models) > 0


def test_recordings_seeded_examples(qtbot, tmp_path):
    from obrian_desktop.core.examples import seed_example_recordings

    state = DesktopState(path=tmp_path / "state.json")
    assert seed_example_recordings(state)
    ctx = make_context(state)
    engine, controllers = build_engine(ctx)
    recs = controllers["recordingsCtl"]
    recs.refresh()
    assert len(recs.items) == 3


def test_settings_persist(tmp_path):
    state = DesktopState(path=tmp_path / "state.json")
    state.update_settings(theme="light", default_device="cpu")
    state2 = DesktopState(path=tmp_path / "state.json")
    assert state2.settings.theme == "light"
    assert state2.settings.default_device == "cpu"


def test_run_entrypoint(qtbot, tmp_path, monkeypatch):
    """run() wires the shell, seeds examples, bootstraps, exits cleanly."""
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    import obrian_desktop.app as appmod

    monkeypatch.setenv("OBRIAN_HOME", str(tmp_path / "obrian"))
    # exec() returns immediately so run() completes without a real event loop.
    # QApplication shadows QGuiApplication.exec in the MRO — patch both.
    monkeypatch.setattr(QGuiApplication, "exec", lambda self: 0)
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)
    code = appmod.run(["obrian-desktop"])
    assert code == 0


def test_main_module(monkeypatch):
    import obrian_desktop.__main__ as m

    called = []
    monkeypatch.setattr("obrian_desktop.app.run", lambda argv: called.append(argv) or 0)
    assert m.main() == 0
    assert called == [["obrian-desktop"]] or called
