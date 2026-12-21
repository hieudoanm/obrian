"""Projects export — write a self-describing manifest JSON to a folder."""

from __future__ import annotations

from PySide6.QtCore import Signal, Slot

from obrian_desktop.core.project_export import build_manifest, write_manifest


class ExportMixin:
    """Export state lives on the controller (see ``__init__.py``)."""

    projectExported = Signal(str)

    @Slot(str)
    def exportProject(self, directory: str) -> None:
        """Write ``<name>.project.json`` into ``directory``."""
        if not self._selected or not directory:
            return
        project = self.ctx.state.project(self._selected)
        if project is None:
            self.errorOccurred.emit("Project not found")
            return
        items = [
            {
                **row,
                "resolved": {
                    "name": row.get("name", ""),
                    "exists": bool(row.get("exists")),
                    **({"path": row["path"]} if row.get("path") else {}),
                },
            }
            for row in self._items
        ]
        try:
            path = write_manifest(build_manifest(project, items), directory)
        except OSError as exc:
            self.errorOccurred.emit(f"Export failed: {exc}")
            return
        self.projectExported.emit(str(path))
