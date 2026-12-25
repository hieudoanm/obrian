"""End-to-end capture: navigate every page in both themes, offscreen.

Renders with ``QT_QPA_PLATFORM=offscreen`` and grabs each page into
``e2e/screenshots/<theme>/NN-name.png``. All data is mock — recordings are
seeded via ``seed_example_recordings`` into a throwaway state dir; the SDK is
never pointed at real user data.

With ``--record`` the whole navigation is also captured as a frame sequence
and encoded by ffmpeg into ``demo.mp4`` + ``demo.gif`` next to the
screenshots (GIF for README embeds, MP4 for higher quality).

Run from ``packages/apps/desktop/qt``:

    uv run python e2e/capture.py [--record] [--fps 10]
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

QT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QT_DIR / "src"))

from media import FrameRecorder  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402
from PySide6.QtQuickControls2 import QQuickStyle  # noqa: E402

from obrian_desktop.app import build_engine, make_context  # noqa: E402
from obrian_desktop.controllers.app_controller import PAGES  # noqa: E402
from obrian_desktop.core.examples import seed_example_recordings  # noqa: E402
from obrian_desktop.core.state import DesktopState  # noqa: E402

ROOT = QT_DIR / "e2e" / "screenshots"
W, H = 1600, 900  # 16:9


def run_theme(qapp: QGuiApplication, theme: str, record: bool = False, fps: int = 10) -> list[Path]:
    state = DesktopState(path=Path(tempfile.mkdtemp()) / "state.db")
    ctx = make_context(state)
    seed_example_recordings(state)

    engine, controllers = build_engine(ctx)
    app = controllers["app"]
    controllers["settingsCtl"].setTheme(theme)

    window = engine.rootObjects()[0]
    window.setWidth(W)
    window.setHeight(H)
    window.show()

    recorder = FrameRecorder(window, fps=fps) if record else None

    out_dir = ROOT / theme
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_png in out_dir.glob("*.png"):
        old_png.unlink()
    shots: list[Path] = []
    shot_idx = [0]

    def shoot(name: str) -> None:
        for _ in range(30):
            qapp.processEvents()
            time.sleep(0.02)
        img = window.grabWindow()
        path = out_dir / f"{shot_idx[0]:02d}-{name}.png"
        shot_idx[0] += 1
        img.save(str(path))
        print(path)
        shots.append(path)

    pages = list(PAGES)
    idx = [0]

    def step() -> None:
        if idx[0] < len(pages):
            page = pages[idx[0]]
            app.navigate(page)
            QTimer.singleShot(600, lambda: shoot(page) or next_step())
        else:
            detail_step()

    def next_step() -> None:
        idx[0] += 1
        step()

    def detail_step() -> None:
        app.navigate("models")
        models = controllers["modelsCtl"]
        models.refresh()
        qapp.processEvents()
        if models.models:
            models.openModel(models.models[0]["id"])
            QTimer.singleShot(600, lambda: shoot("model-detail") or rec_detail())
        else:
            rec_detail()

    def rec_detail() -> None:
        app.navigate("recordings")
        recs = controllers["recordingsCtl"]
        recs.refresh()
        qapp.processEvents()
        if recs.items:
            recs.openRecording(recs.items[0]["id"])
            deadline = time.time() + 5
            while time.time() < deadline and not recs.session.inspect:
                qapp.processEvents()
                time.sleep(0.05)
            QTimer.singleShot(600, lambda: shoot("recording-detail") or done())
        else:
            done()

    def done() -> None:
        QTimer.singleShot(100, lambda: qapp.quit())

    # Wait for bootstrap splash to clear before shooting anything.
    app.bootstrap()
    deadline = time.time() + 60
    while time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.05)
        if app.ready or app.bootError:
            break
    if app.bootError:
        raise RuntimeError(f"bootstrap failed: {app.bootError}")

    QTimer.singleShot(800, step)
    qapp.exec()
    if recorder is not None:
        n = recorder.stop()
        try:
            media = recorder.encode(out_dir)
        finally:
            recorder.cleanup()
        print(f"{theme}: recorded {n} frames -> {[str(p) for p in media]}")
    return shots


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--theme", choices=["light", "dark"], default=None)
    parser.add_argument(
        "--record", action="store_true", help="also encode demo.mp4 + demo.gif via ffmpeg"
    )
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be a positive integer")

    # Each theme gets its own process: fresh engine + isolated state dir.
    if args.theme is None:
        import subprocess

        rc = 0
        for theme in ("light", "dark"):
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--theme", theme]
                + (["--record", "--fps", str(args.fps)] if args.record else []),
                check=False,
            )
            rc = rc or proc.returncode
        return rc

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QQuickStyle.setStyle("Basic")
    qapp = QGuiApplication(sys.argv)

    try:
        shots = run_theme(qapp, args.theme, record=args.record, fps=args.fps)
    except Exception as exc:  # noqa: BLE001 - surface as non-zero exit
        print(f"{args.theme}: FAILED {exc}")
        return 1
    print(f"{args.theme}: {len(shots)} screenshots -> {ROOT / args.theme}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
