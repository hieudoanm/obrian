"""Projects session — project list, selection, CRUD, notes."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, Signal, Slot


class SessionMixin:
    """Session state lives on the controller (see ``__init__.py``)."""

    projectsChanged = Signal()
    selectionChanged = Signal()
    errorOccurred = Signal(str)

    # -- props -----------------------------------------------------------------

    @Property("QVariantList", notify=projectsChanged)
    def projects(self) -> list[dict[str, Any]]:
        return self._projects

    @Property(str, notify=selectionChanged)
    def selectedId(self) -> str:
        return self._selected

    @Property(bool, notify=selectionChanged)
    def hasSelection(self) -> bool:
        return bool(self._selected)

    @Property(str, notify=selectionChanged)
    def name(self) -> str:
        return str(self._detail.get("name") or "")

    @Property(str, notify=selectionChanged)
    def description(self) -> str:
        return str(self._detail.get("description") or "")

    @Property(str, notify=selectionChanged)
    def notes(self) -> str:
        return str(self._detail.get("notes") or "")

    @Property(int, notify=selectionChanged)
    def itemCount(self) -> int:
        return len(self._items)

    # -- slots -----------------------------------------------------------------

    @Slot()
    def refresh(self) -> None:
        self._projects = self.ctx.state.projects()
        self.projectsChanged.emit()
        if self._selected:
            self._reload_detail()

    @Slot(str)
    def selectProject(self, project_id: str) -> None:
        if project_id == self._selected:
            return
        self._selected = project_id if project_id in {p["id"] for p in self._projects} else ""
        self._reload_detail()

    @Slot(str, str)
    def createProject(self, name: str, description: str = "") -> None:
        pid = self.ctx.state.create_project(name, description)
        self.refresh()
        self.selectProject(pid)

    @Slot(str, str, str)
    def saveProject(self, name: str, description: str, notes: str) -> None:
        """Persist all editable project fields at once."""
        if not self._selected:
            return
        ok = self.ctx.state.update_project(
            self._selected, name=name, description=description, notes=notes
        )
        if not ok:
            self.errorOccurred.emit("Could not save project")
            return
        self._reload_detail()

    @Slot()
    def deleteProject(self) -> None:
        if not self._selected:
            return
        self.ctx.state.delete_project(self._selected)
        self._selected = ""
        self._detail = {}
        self._items = []
        self.selectionChanged.emit()
        self.workspaceChanged.emit()
        self.refresh()

    # -- internals ---------------------------------------------------------------

    def _reload_detail(self) -> None:
        if not self._selected:
            self._detail = {}
            self._items = []
        else:
            self._detail = self.ctx.state.project(self._selected) or {}
            self._items = self._resolve_items(self.ctx.state.project_items(self._selected))
        self.selectionChanged.emit()
        self.workspaceChanged.emit()
