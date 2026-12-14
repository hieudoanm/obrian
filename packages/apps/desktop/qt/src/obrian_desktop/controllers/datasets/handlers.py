"""Task-completion handlers for the datasets controller (registry + viewer)."""

from __future__ import annotations

from typing import Any

from obrian_desktop.core.bids import fingerprint, scan_dataset


class TaskHandlersMixin:
    """Dispatches task_finished/task_failed by task id. State lives on the
    controller (see ``__init__.py``)."""

    def _on_task_finished(self, task_id: int, result: Any) -> None:
        if task_id == self._scan_task:
            self._on_scan_done(result)
        elif task_id == self._verify_task:
            self._on_verify_done(result)
        elif task_id == self._validate_task:
            self._on_validate_done(result)
        elif task_id == self._slice_task:
            self._on_slice_done(result)

    def _on_task_failed(self, task_id: int, msg: str) -> None:
        if task_id == self._scan_task:
            self._scan_task = None
            self._scan = {"name": "", "files": [], "error": msg}
            self.detailChanged.emit()
        elif task_id == self._verify_task:
            self._verify_task = None
        elif task_id == self._validate_task:
            self._validate_task = None
            self._validation = {"status": "unavailable", "error": msg, "findings": []}
            self.validationChanged.emit()
        elif task_id == self._slice_task:
            self._slice_task = None

    # -- scan pipeline ------------------------------------------------------------

    def _load_scan(self, ds: Any) -> None:
        """Serve a cached index instantly, then verify freshness in background."""
        cached = self._scan_cache.get(ds.id)
        if cached is None:
            stored = self.ctx.state.dataset_scan(ds.id)
            if stored is not None:
                cached = stored.get("payload")
                self._scan_cache[ds.id] = cached
        if cached:
            self._scan = cached
            self.detailChanged.emit()
            self._verify_task = self.ctx.tasks.submit(
                lambda: fingerprint(ds.root), name=f"verify {ds.name}"
            )
        else:
            self._run_scan(ds)

    def _run_scan(self, ds: Any) -> None:
        def work(handle: Any) -> dict[str, Any]:
            max_entries = 50000
            return scan_dataset(
                ds.root,
                progress=lambda n, f: handle.report(
                    min(0.99, n / max(1, max_entries)), f"scanning {f}"
                ),
                cancelled=lambda: handle.cancelled,
            )

        self._scan_task = self.ctx.tasks.submit(work, name=f"scan {ds.name}")
        self.detailChanged.emit()

    # -- scan pipeline ------------------------------------------------------------

    # -- scan / verify / validate results ---------------------------------------

    def _on_scan_done(self, result: dict[str, Any]) -> None:
        self._scan_task = None
        ds = self._selected
        self._scan = result
        if ds is not None:
            self._scan_cache[ds.id] = result
            try:
                self.ctx.state.save_dataset_scan(ds.id, result, result.get("stamp") or {})
            except Exception:
                pass  # cache is best-effort; never block the UI on it
            kind = "bids" if result.get("is_bids") else ""
            if kind != ds.kind:
                self.ctx.state.set_dataset_kind(ds.id, kind)
        self.detailChanged.emit()

    def _on_verify_done(self, stamp: dict[str, Any]) -> None:
        self._verify_task = None
        ds = self._selected
        cached = self._scan_cache.get(ds.id) if ds is not None else None
        old = (cached or {}).get("stamp") or {}
        # fingerprint() adds ok/truncated keys — compare the shared fields only
        fresh = (
            cached is not None
            and old.get("entries") == stamp.get("entries")
            and old.get("max_mtime") == stamp.get("max_mtime")
        )
        if fresh:
            return  # unchanged — keep the cached index
        if ds is not None:
            self.ctx.state.clear_dataset_scan(ds.id)
            self._scan_cache.pop(ds.id, None)
            self._run_scan(ds)

    def _on_validate_done(self, result: dict[str, Any]) -> None:
        self._validate_task = None
        self._validation = result
        self.validationChanged.emit()
