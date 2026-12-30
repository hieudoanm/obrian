"""Spatial controller — channel-position projection for the topo view."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, QObject, Signal

from obrian_desktop.controllers.recordings import builders_rows as br
from obrian_desktop.controllers.recordings.session import RecordingSession
from obrian_desktop.core.context import DesktopContext


class SpatialController(QObject):
    spatialChanged = Signal()

    def __init__(self, ctx: DesktopContext, session: RecordingSession) -> None:
        super().__init__()
        self.ctx = ctx
        self.session = session
        self._surface_heat: list[float] = []
        self._surface_loading = False
        self._surface_path = ""

    @Property(bool, notify=spatialChanged)
    def spatialAvailable(self) -> bool:
        insp = self.session.inspect or {}
        return bool(insp.get("has_positions")) or self.surfaceAvailable

    @Property(bool, notify=spatialChanged)
    def positionsAvailable(self) -> bool:
        return bool((self.session.inspect or {}).get("has_positions"))

    # -- surface (GIFTI) vertex heatmap -----------------------------------------

    @Property(bool, notify=spatialChanged)
    def surfaceAvailable(self) -> bool:
        insp = self.session.inspect or {}
        return bool(insp.get("ok")) and str(insp.get("format", "")).endswith("gii")

    @Property("QVariantList", notify=spatialChanged)
    def surfaceHeatmap(self) -> list[float]:
        """Per-vertex mean-abs intensity, decimated — empty until computed."""
        return list(self._surface_heat)

    @Property(int, notify=spatialChanged)
    def surfaceVertices(self) -> int:
        return int((self.session.inspect or {}).get("n_channels") or 0)

    @Property(bool, notify=spatialChanged)
    def surfaceLoading(self) -> bool:
        return self._surface_loading

    @Property("QVariantList", notify=spatialChanged)
    def spatialNames(self) -> list[str]:
        return br.spatial_names(self.spatialPoints)

    @Property("QVariantList", notify=spatialChanged)
    def spatialPoints(self) -> list[dict[str, Any]]:
        return br.spatial_points(self.session.inspect)

    def on_session_changed(self) -> None:
        self.spatialChanged.emit()
        self._maybe_load_surface()

    def _maybe_load_surface(self) -> None:
        """Compute the vertex heatmap off-thread when a surface file opens."""
        entry = self.session.current
        insp = self.session.inspect or {}
        if not (entry and insp.get("ok") and str(insp.get("format", "")).endswith("gii")):
            if self._surface_heat:
                self._surface_heat = []
                self._surface_path = ""
                self.spatialChanged.emit()
            return
        path = str(entry.path)
        if path == self._surface_path or self._surface_loading:
            return
        self._surface_path = path
        self._surface_loading = True
        self.spatialChanged.emit()

        def work(_handle):
            return self._compute_heatmap(path)

        task_id = self.ctx.tasks.submit(work, name="surface heatmap")

        def on_done(tid: int, result: Any) -> None:
            if tid != task_id:
                return
            self.ctx.tasks.task_finished.disconnect(on_done)
            self.ctx.tasks.task_failed.disconnect(on_fail)
            self._surface_loading = False
            self._surface_heat = list(result or [])
            self.spatialChanged.emit()

        def on_fail(tid: int, _msg: str) -> None:
            if tid != task_id:
                return
            self.ctx.tasks.task_finished.disconnect(on_done)
            self.ctx.tasks.task_failed.disconnect(on_fail)
            self._surface_loading = False
            self._surface_heat = []
            self.spatialChanged.emit()

        self.ctx.tasks.task_finished.connect(on_done)
        self.ctx.tasks.task_failed.connect(on_fail)

    @staticmethod
    def _compute_heatmap(path: str, max_vertices: int = 2048) -> list[float]:
        """Mean-abs intensity per vertex, vertex-decimated for the strip.

        Uses the full time range the window reader bounds itself to —
        vertices are rows, so row-count never explodes in memory beyond
        the window reader's own decimation.
        """
        import numpy as np

        # direct load, not read_window: surface series carry no sampling
        # rate, so time-windowed reading is meaningless — but the heatmap
        # averages over ALL frames and needs no time axis at all
        from obrian.data.formats import load_recording

        rec = load_recording(path)
        arr = np.asarray(rec.data, dtype=np.float32)
        if arr.ndim != 2:
            return []
        heat = np.abs(arr).mean(axis=1)
        # ceil division — the output never exceeds max_vertices entries
        step = max(1, -(-arr.shape[0] // max_vertices))
        return heat[::step].astype(float).tolist()
