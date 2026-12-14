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

    @Property(str, notify=filesChanged)
    def compareName(self) -> str:
        return Path(self._compare).name if self._compare else ""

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
    def setCompareFile(self, path: str) -> None:
        """Render ``path`` alongside the current selection (figures prefixed B)."""
        if not path or not Path(path).exists():
            self.errorOccurred.emit("Compare file not found")
            return
        self._compare = path
        self.filesChanged.emit()
        if self._selected:
            self.render(self._selected)

    @Slot()
    def clearCompare(self) -> None:
        if self._compare is None:
            return
        self._compare = None
        self.filesChanged.emit()
        if self._selected:
            self.render(self._selected)

    @Slot(str)
    def render(self, path: str) -> None:
        if not path or self._busy:
            return
        self._busy = True
        self._selected = path
        self.figuresChanged.emit()
        self._task = self.ctx.tasks.submit(
            lambda: _render(path, self.ctx.sdk, self._compare), name="visualize"
        )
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


def _render(path: str, sdk: Any, compare: str | None = None) -> dict[str, Any]:
    from obrian_desktop.core.viz import visualize

    rep = visualize(path, sdk)
    if not compare:
        return rep
    rep["compare"] = Path(compare).name
    try:
        other = visualize(compare, sdk)
    except Exception as exc:
        rep["compare_error"] = f"{type(exc).__name__}: {exc}"
        return rep
    if other.get("ok"):
        for fig in other.get("figures", []):
            fig["title"] = "B · " + fig.get("title", "")
        rep["figures"] = rep.get("figures", []) + other["figures"]
    else:
        rep["compare_error"] = other.get("error", "unavailable")
    return rep
