"""Projects export — write a self-describing manifest JSON to a folder."""

from __future__ import annotations

from PySide6.QtCore import Signal, Slot

from obrian_desktop.core.project_archive import (
    build_manifest_v2,
    export_archive,
    import_archive,
    write_manifest_v2,
)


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
            path = write_manifest_v2(build_manifest_v2(project, items), directory)
        except OSError as exc:
            self.errorOccurred.emit(f"Export failed: {exc}")
            return
        self.projectExported.emit(str(path))

    @Slot(str, bool, str)
    def exportProjectArchive(
        self, directory: str, include_recordings: bool, path_mode: str = "full"
    ) -> None:
        """Write ``<name>.obrian-project.zip`` — manifest + result bundles."""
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
            path, estimate = export_archive(
                self.ctx.state,
                project,
                items,
                directory,
                include_recordings=include_recordings,
                path_mode=path_mode,
            )
        except (OSError, ValueError) as exc:
            self.errorOccurred.emit(f"Archive export failed: {exc}")
            return
        self.projectExported.emit(
            f"{path} ({estimate['n_files']} files, {estimate['bytes'] / 1e6:.1f} MB)"
        )

    @Slot(str)
    def importProjectArchive(self, archive_path: str) -> None:
        """Import a ``.obrian-project.zip``; runs off the GUI thread."""
        if not archive_path:
            return

        try:
            result = import_archive(self.ctx.state, archive_path)
        except (OSError, ValueError, KeyError) as exc:
            self.errorOccurred.emit(f"Import failed: {exc}")
            return
        self.refresh()
        self.projectExported.emit(
            f"Imported '{result['name']}': {result['n_linked']} items linked"
            + (f", {result['n_unresolved']} unresolved" if result["n_unresolved"] else "")
        )
