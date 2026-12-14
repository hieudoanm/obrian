"""File/volume viewer — lazy NIfTI slices with time + window controls."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, Signal, Slot

from obrian_desktop.core.volume import inspect_volume, read_slice

_SLICE_KEYS = (
    "ok",
    "axis",
    "index",
    "max_index",
    "time",
    "time_max",
    "orientation",
    "voxel",
    "world_mm",
    "window",
    "png_b64",
    "min",
    "max",
    "mean",
    "std",
    "n_nan",
    "error",
)


class ViewerMixin:
    """Viewer state lives on the controller (see ``__init__.py``)."""

    sliceChanged = Signal()

    # -- file / volume viewer -----------------------------------------------------

    @Property("QVariantMap", notify=sliceChanged)
    def fileInfo(self) -> dict[str, Any]:
        f = self._file or {}
        keys = (
            "path",
            "name",
            "kind",
            "modality",
            "datatype",
            "rel",
            "subject",
            "session",
            "task",
            "run",
            "acq",
            "suffix",
            "inspectable",
        )
        return {k: f.get(k) for k in keys}

    @Property("QVariantMap", notify=sliceChanged)
    def volumeInfo(self) -> dict[str, Any]:
        return dict(self._vol or {})

    @Property("QVariantMap", notify=sliceChanged)
    def sliceInfo(self) -> dict[str, Any]:
        s = self._slice or {}
        return {k: s.get(k) for k in _SLICE_KEYS}

    # -- slots ---------------------------------------------------------------------

    @Slot(str)
    def openFile(self, path: str) -> None:
        f = next((x for x in (self._scan or {}).get("files", []) if x["path"] == path), None)
        if f is None:
            return
        self._file = f
        self._vol = inspect_volume(path) if f["kind"] == "volume" else None
        self._slice = None
        self._slice_time = 0
        self._window = (None, None)
        if self._vol and self._vol.get("ok"):
            self._request_slice("axial", -1)
        self.sliceChanged.emit()

    @Slot(str)
    def setSliceAxis(self, axis: str) -> None:
        self._request_slice(axis, -1)

    @Slot(int)
    def setSliceIndex(self, index: int) -> None:
        self._request_slice((self._slice or {}).get("axis", "axial"), index)

    @Slot(int)
    def setSliceTime(self, t: int) -> None:
        self._slice_time = max(0, int(t))
        self._request_slice(
            (self._slice or {}).get("axis", "axial"),
            (self._slice or {}).get("index", -1),
        )

    @Slot(float, float)
    def setSliceWindow(self, vmin: float, vmax: float) -> None:
        """Display intensity window only — never modifies stored data."""
        self._window = (vmin, vmax)
        self._request_slice(
            (self._slice or {}).get("axis", "axial"),
            (self._slice or {}).get("index", -1),
        )

    @Slot()
    def resetSliceWindow(self) -> None:
        self._window = (None, None)
        self._request_slice(
            (self._slice or {}).get("axis", "axial"),
            (self._slice or {}).get("index", -1),
        )

    # -- internals -------------------------------------------------------------------

    def _request_slice(self, axis: str, index: int) -> None:
        path = (self._file or {}).get("path", "")
        if not path:
            return
        vmin, vmax = self._window

        def work() -> dict[str, Any]:
            return read_slice(
                path, axis=axis, index=index, time=self._slice_time, vmin=vmin, vmax=vmax
            )

        # Cancel the superseded request, then track only the newest — stale
        # results are also dropped by the task-id guard in ``_on_task_finished``.
        if self._slice_task is not None:
            self.ctx.tasks.cancel(self._slice_task)
        self._slice_task = self.ctx.tasks.submit(work, name="volume slice")
        self.sliceChanged.emit()

    def _on_slice_done(self, result: dict[str, Any]) -> None:
        self._slice_task = None
        self._slice = result if result.get("ok") else {"ok": False, "error": result.get("error")}
        self.sliceChanged.emit()
