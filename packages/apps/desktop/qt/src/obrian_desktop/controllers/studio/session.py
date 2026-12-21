"""Studio session — file list, selection, render dispatch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, Signal, Slot

from obrian_desktop.core.studio_signal import is_signal_file


class SessionMixin:
    """Session state lives on the controller (see ``__init__.py``)."""

    filesChanged = Signal()
    errorOccurred = Signal(str)

    # -- props -----------------------------------------------------------------

    @Property("QVariantList", notify=filesChanged)
    def files(self) -> list[dict[str, Any]]:
        return self._files

    @Property(str, notify=filesChanged)
    def selected(self) -> str:
        return self._selected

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
        self._task = self.ctx.tasks.submit(lambda: _render(path, self.ctx.sdk), name="visualize")
        self._wire()
        self._kick_viewer(path)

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

    def _kick_viewer(self, path: str) -> None:
        """Reset + submit an interactive-viewer window for signal files."""
        self._v_offset = 0.0
        self._v_span = 10.0
        self._v_duration = None
        self._v_result = {}
        self._v_available = is_signal_file(path)
        self._v_channels = None
        if self._v_available:
            self._submit_view(path)
        self.viewerChanged.emit()


def _render(path: str, sdk: Any) -> dict[str, Any]:
    from obrian_desktop.core.viz import visualize

    return visualize(path, sdk)
