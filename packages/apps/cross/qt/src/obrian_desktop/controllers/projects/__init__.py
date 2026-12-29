"""Research Projects controller — project model, associations, workspace, export."""

from __future__ import annotations

from PySide6.QtCore import QObject

from obrian_desktop.controllers.projects.export import ExportMixin
from obrian_desktop.controllers.projects.items import ItemsMixin
from obrian_desktop.controllers.projects.session import SessionMixin
from obrian_desktop.core.context import DesktopContext


class ProjectsController(SessionMixin, ItemsMixin, ExportMixin, QObject):
    """Context property ``projectsCtl`` — one facade for the page."""

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        QObject.__init__(self, parent)
        self.ctx = ctx
        self._projects: list[dict] = []
        self._selected = ""
        self._detail: dict = {}
        self._items: list[dict] = []
        self._picker_kind = "recording"
