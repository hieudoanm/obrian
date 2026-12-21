"""Visualization Studio controller — render files/results to figure PNGs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.viz import visualize


class StudioController(QObject):
    filesChanged = Signal()
    figuresChanged = Signal()
    errorOccurred = Signal(str)

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._files: list[dict[str, Any]] = []
        self._selected = ""
        self._figures: list[dict[str, Any]] = []
        self._info: dict[str, Any] = {}
        self._busy = False
        self._task: int | None = None
        self._wired = False

    # -- props -----------------------------------------------------------------

    @Property("QVariantList", notify=filesChanged)
    def files(self) -> list[dict[str, Any]]:
        return self._files

    @Property(str, notify=filesChanged)
    def selected(self) -> str:
        return self._selected

    @Property("QVariantList", notify=figuresChanged)
    def figures(self) -> list[dict[str, Any]]:
        return self._figures

    @Property("QVariantMap", notify=figuresChanged)
    def info(self) -> dict[str, Any]:
        return dict(self._info)

    @Property(bool, notify=figuresChanged)
    def busy(self) -> bool:
        return self._busy

    # -- slots -------------------------------------------------------------------

    @Slot()
    def refresh(self) -> None:
        recs = [{"path": r.path, "name": r.name} for r in self.ctx.state.recordings if r.exists]
        results = self._result_files()
        self._files = [{"path": p, "name": Path(p).name, "kind": "result"} for p in results] + [
            {"path": r["path"], "name": r["name"], "kind": "recording"} for r in recs
        ]
        self.filesChanged.emit()

    @Slot(str)
    def selectFile(self, path: str) -> None:
        self._selected = path
        self.filesChanged.emit()
        if path:
            self.render(path)

    @Slot(str)
    def render(self, path: str) -> None:
        if not path or self._busy:
            return
        self._busy = True
        self._selected = path
        self.figuresChanged.emit()
        self._task = self.ctx.tasks.submit(lambda: visualize(path, self.ctx.sdk), name="visualize")
        self._wire()

    # -- internals -----------------------------------------------------------------

    def _result_files(self) -> list[str]:
        dirs = []
        try:
            dirs.append(Path(self.ctx.sdk.runtime.config.results_dir))
        except Exception:
            pass
        custom = self.ctx.state.settings.output_dir
        if custom:
            dirs.append(Path(custom))
        out = []
        for d in dirs:
            try:
                out.extend(str(p) for p in sorted(d.glob("*.obrian")))
            except OSError:
                continue
        return out

    def _wire(self) -> None:
        if self._wired:
            return
        self._wired = True
        self.ctx.tasks.task_finished.connect(self._on_done)
        self.ctx.tasks.task_failed.connect(self._on_failed)

    def _on_done(self, task_id: int, result: dict[str, Any]) -> None:
        if task_id != self._task:
            return
        self._task = None
        self._busy = False
        if result.get("ok"):
            self._figures = result.get("figures", [])
            self._info = {k: v for k, v in result.items() if k not in ("figures", "ok")}
        else:
            self._figures = []
            self._info = {"error": result.get("error", "visualisation failed")}
            self.errorOccurred.emit(self._info["error"])
        self.figuresChanged.emit()

    def _on_failed(self, task_id: int, msg: str) -> None:
        if task_id != self._task:
            return
        self._task = None
        self._busy = False
        self._figures = []
        self._info = {"error": msg}
        self.figuresChanged.emit()
        self.errorOccurred.emit(msg)
