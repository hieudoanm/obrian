"""Saved-results list + bundle detail (ExperimentsController mixin)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Slot

from obrian_desktop.controllers.experiments.helpers import (
    _peek_bundle,
    _preprocess_summary,
    _short,
)


class ResultsMixin:
    """Results state — expects ctx/_results/_paths/_selected/_results_error."""

    def _results_list(self) -> list[dict[str, Any]]:
        return self._results

    def _empty_text(self) -> str:
        return "No saved results — run an experiment to produce a .obrian bundle."

    def _detail_visible(self) -> bool:
        return self._selected is not None

    def _detail_map(self) -> dict[str, Any]:
        if self._selected is None:
            return {
                "title": "",
                "meta": "",
                "prov": "",
                "openEnabled": False,
                "exportEnabled": False,
            }
        path = self._selected
        meta = _peek_bundle(path)
        prov = meta.get("provenance") or {}
        lines = [
            f"File: {path}",
            f"Task: {meta.get('task', '—')}    "
            f"Duration: {meta.get('duration_seconds') or '—'} s    "
            f"Version: {meta.get('model_version', '—')}",
        ]
        if prov:
            dev = prov.get("device") or (prov.get("runtime") or {}).get("device")
            rec = prov.get("recording", prov.get("input", "—"))
            lines.append(f"Device: {dev or '—'}    Recording: {rec}")
            lines.append(f"Input preprocessing: {_preprocess_summary(prov)}")
        return {
            "title": meta.get("model", path.stem),
            "meta": "\n".join(lines),
            "prov": "Provenance: " + (_short(prov) if prov else "none recorded"),
            "openEnabled": True,
            "exportEnabled": True,
        }

    @Slot()
    def refresh(self) -> None:
        self._load_results()
        self.batchChanged.emit()  # recordings/models may have changed too
        set_status = getattr(self.ctx, "set_status", None)
        if callable(set_status):
            running = (
                "running…" if self._running_task is not None else f"{len(self._results)} results"
            )
            set_status(running)

    def _results_dirs(self) -> list[Path]:
        dirs = []
        try:
            dirs.append(self.ctx.sdk.runtime.config.results_dir)
        except Exception:
            pass
        custom = self.ctx.state.settings.output_dir
        if custom:
            dirs.append(Path(custom))
        return dirs

    def _load_results(self) -> None:
        self._results = []
        self._paths = []
        self._results_error = ""
        seen = set()
        try:
            for d in self._results_dirs():
                if not d.is_dir():
                    continue
                for p in sorted(d.glob("*.obrian"), key=lambda x: x.stat().st_mtime, reverse=True):
                    if p in seen:
                        continue
                    seen.add(p)
                    meta = _peek_bundle(p)
                    shape = meta.get("output_shape") or (meta.get("metadata") or {}).get(
                        "output_shape"
                    )
                    self._results.append(
                        {
                            "model": meta.get("model", p.stem),
                            "shape": str(shape) if shape else "—",
                            "duration": f"{meta.get('duration_seconds') or '—'} s",
                            "file": p.name,
                        }
                    )
                    self._paths.append(p)
        except Exception as e:
            self._results_error = str(e)
        self.resultsChanged.emit()

    @Slot(int)
    def selectResult(self, index: int) -> None:
        if index < 0:
            self._selected = None
            self.detailChanged.emit()
            return
        if index < len(self._paths):
            self._selected = self._paths[index]
            self.detailChanged.emit()

    @Slot()
    def openBundle(self) -> None:
        # QML FileDialog sets _picked_bundle then calls confirmOpenBundle().
        pass

    @Slot(str)
    def pickBundle(self, path: str) -> None:
        p = Path(path)
        if p.suffix == ".obrian" and p.exists():
            self._selected = p
            self.detailChanged.emit()

    @Slot()
    def exportCopy(self) -> None:
        # QML FileDialog sets _export_dest then calls confirmExport().
        pass

    @Slot(str)
    def confirmExport(self, dest: str) -> None:
        if self._selected is None or not dest:
            return
        import shutil

        shutil.copy2(self._selected, dest)
        self.ctx.state.log("experiment_saved", f"Exported {Path(dest).name}")
        set_status = getattr(self.ctx, "set_status", None)
        if callable(set_status):
            set_status(f"Exported to {dest}")
