"""Root controller — navigation, status bar, modal messages for QML."""

from __future__ import annotations

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.controllers.theme import Theme
from obrian_desktop.core.context import DesktopContext

PAGES = (
    "overview",
    "models",
    "recordings",
    "datasets",
    "workbench",
    "bench",
    "studio",
    "projects",
    "experiments",
    "tasks",
    "settings",
)


class AppController(QObject):
    """Context property ``app`` — shell-level state shared by all pages."""

    pageChanged = Signal()
    statusChanged = Signal()
    messageRequested = Signal(str, str)  # title, body — QML shows a dialog
    themeChanged = Signal()
    readyChanged = Signal()
    bootErrorChanged = Signal()

    def __init__(self, ctx: DesktopContext, theme: Theme, parent: QObject | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self._theme = theme
        self._page = "overview"
        self._status = "Ready"
        self._ready = False
        self._boot_error = ""
        self._boot_task: int | None = None
        self.ctx.tasks.task_finished.connect(self._on_boot_finished)
        self.ctx.tasks.task_failed.connect(self._on_boot_failed)

    # -- navigation ---------------------------------------------------------

    @Property(str, notify=pageChanged)
    def currentPage(self) -> str:
        return self._page

    @Slot(str)
    def navigate(self, key: str) -> None:
        if key in PAGES and key != self._page:
            self._page = key
            self.pageChanged.emit()
            # Pages refresh on show, mirroring the old show_page() behaviour.
            ctl = getattr(self.ctx, f"ctl_{key}", None)
            refresh = getattr(ctl, "refresh", None)
            if callable(refresh):
                refresh()

    # -- startup ------------------------------------------------------------

    @Property(bool, notify=readyChanged)
    def ready(self) -> bool:
        return self._ready

    @Property(str, notify=bootErrorChanged)
    def bootError(self) -> str:
        return self._boot_error

    @Slot()
    def bootstrap(self) -> None:
        """Warm the SDK on a worker thread; QML splash stays until ``ready``."""
        if self._ready or self._boot_task is not None:
            return
        self._boot_error = ""
        self.bootErrorChanged.emit()
        self._boot_task = self.ctx.tasks.submit(self._warm_up, name="startup")

    @Slot()
    def retryBootstrap(self) -> None:
        self._ready = False
        self.readyChanged.emit()
        self.bootstrap()

    def _warm_up(self) -> None:
        # Forces lazy BrainRuntime construction + catalogue scan off the GUI thread.
        self.ctx.sdk.status()
        self.ctx.sdk.list_models()

    def _on_boot_finished(self, task_id: int, _result: object) -> None:
        if task_id != self._boot_task:
            return
        self._boot_task = None
        self._ready = True
        self.readyChanged.emit()
        self._refresh_all()

    def _on_boot_failed(self, task_id: int, msg: str) -> None:
        if task_id != self._boot_task:
            return
        self._boot_task = None
        self._boot_error = msg
        self.bootErrorChanged.emit()

    def _refresh_all(self) -> None:
        for key in PAGES:
            ctl = getattr(self.ctx, f"ctl_{key}", None)
            refresh = getattr(ctl, "refresh", None)
            if callable(refresh):
                refresh()

    # -- status bar ---------------------------------------------------------

    @Property(str, notify=statusChanged)
    def statusMessage(self) -> str:
        return self._status

    @Slot(str)
    def setStatus(self, text: str) -> None:
        self._status = text
        self.statusChanged.emit()

    # -- modal messages -----------------------------------------------------

    @Slot(str, str)
    def notify(self, title: str, text: str) -> None:
        self.messageRequested.emit(title, text)

    # -- theme --------------------------------------------------------------

    @Property(QObject, constant=True)
    def theme(self) -> Theme:
        return self._theme
