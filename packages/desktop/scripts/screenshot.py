"""Render offscreen screenshots of every page into screenshots/."""

import sys
import time
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtQuickControls2 import QQuickStyle

from obrian_desktop.app import build_engine, make_context
from obrian_desktop.core.state import DesktopState

OUT = Path(__file__).resolve().parent.parent / "screenshots"
W, H = 1600, 900  # 16:9


def main() -> int:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    state = DesktopState(path=Path.home() / ".obrian" / "desktop-state.json")
    # keep real user state read-only-ish: use a temp copy for seeding
    import tempfile

    tmp = Path(tempfile.mkdtemp()) / "state.json"
    qapp = QGuiApplication(sys.argv)
    QQuickStyle.setStyle("Basic")
    state = DesktopState(path=tmp)
    ctx = make_context(state)

    # Drop previous renders so stale shots never linger.
    OUT.mkdir(parents=True, exist_ok=True)
    for old_png in OUT.glob("*.png"):
        old_png.unlink()

    from obrian_desktop.core.examples import seed_example_recordings

    seed_example_recordings(state)

    engine, controllers = build_engine(ctx)
    app = controllers["app"]

    # Wait for the bootstrap splash to clear before shooting anything.
    app.bootstrap()
    deadline = time.time() + 60
    while time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.05)
        if app.ready or app.bootError:
            break
    if app.bootError:
        print("bootstrap failed:", app.bootError)
        return 1

    window = engine.rootObjects()[0]
    window.setWidth(W)
    window.setHeight(H)
    window.show()

    shots = []
    shot_idx = [0]

    def shoot(name):
        for _ in range(30):
            qapp.processEvents()
            time.sleep(0.02)
        img = window.grabWindow()
        path = OUT / f"{shot_idx[0]:02d}-{name}.png"
        shot_idx[0] += 1
        img.save(str(path))
        print("saved", path, img.size())
        shots.append(path)

    pages = ["overview", "models", "recordings", "experiments", "settings"]
    idx = [0]

    def step():
        if idx[0] < len(pages):
            app.navigate(pages[idx[0]])
            QTimer.singleShot(600, lambda: shoot(pages[idx[0]]) or next_step())
        else:
            detail_step()

    def next_step():
        idx[0] += 1
        step()

    def detail_step():
        # open first model detail
        models = controllers["modelsCtl"]
        models.refresh()
        qapp.processEvents()
        if models.models:
            models.openModel(models.models[0]["id"])
            QTimer.singleShot(600, lambda: shoot("model-detail") or rec_detail())
        else:
            rec_detail()

    def rec_detail():
        recs = controllers["recordingsCtl"]
        recs.refresh()
        qapp.processEvents()
        if recs.items:
            recs.openRecording(recs.items[0]["id"])
            QTimer.singleShot(600, lambda: shoot("recording-detail") or done())
        else:
            done()

    def done():
        QTimer.singleShot(100, lambda: qapp.quit())

    QTimer.singleShot(800, step)
    qapp.exec()
    return 0


if __name__ == "__main__":
    sys.exit(main())
