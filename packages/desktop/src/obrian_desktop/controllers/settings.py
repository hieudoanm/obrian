"""Settings page controller — preferences form."""

from __future__ import annotations

import sys

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop import __version__
from obrian_desktop.controllers.theme import Theme
from obrian_desktop.core.context import DesktopContext


class SettingsController(QObject):
    changed = Signal()
    saved = Signal()

    def __init__(self, ctx: DesktopContext, theme: Theme, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._theme = theme

    # -- fields ----------------------------------------------------------------

    @Property(str, notify=changed)
    def theme(self) -> str:
        return self.ctx.state.settings.theme

    @Slot(str)
    def setTheme(self, value: str) -> None:
        if value in ("dark", "light", "system"):
            self.ctx.state.settings.theme = value
            self._theme.setMode(value)
            self.changed.emit()

    @Property(str, notify=changed)
    def device(self) -> str:
        return self.ctx.state.settings.default_device or "auto"

    @Slot(str)
    def setDevice(self, value: str) -> None:
        self.ctx.state.settings.default_device = value
        self.changed.emit()

    @Property(str, notify=changed)
    def outputDir(self) -> str:
        return self.ctx.state.settings.output_dir

    @Slot(str)
    def setOutputDir(self, value: str) -> None:
        self.ctx.state.settings.output_dir = value
        self.changed.emit()

    @Property(str, notify=changed)
    def modelsDir(self) -> str:
        try:
            return str(self.ctx.sdk.runtime.config.models_dir)
        except Exception as e:
            return f"unavailable: {e}"

    @Property(str, notify=changed)
    def resultsDir(self) -> str:
        try:
            return str(self.ctx.sdk.runtime.config.results_dir)
        except Exception as e:
            return f"unavailable: {e}"

    @Property(str, notify=changed)
    def appVersion(self) -> str:
        return __version__

    @Property(str, notify=changed)
    def sdkVersion(self) -> str:
        try:
            import obrian

            return obrian.__version__
        except Exception:
            return "?"

    @Property(str, notify=changed)
    def pythonVersion(self) -> str:
        return sys.version.split()[0]

    @Property(str, notify=changed)
    def qtVersion(self) -> str:
        from PySide6.QtCore import qVersion

        return qVersion()

    @Property("QVariantList", notify=changed)
    def aboutRows(self) -> list[dict[str, str]]:
        return [
            {"key": "OBrian Desktop", "value": __version__},
            {"key": "obrian SDK", "value": self.sdkVersion},
            {"key": "Python", "value": self.pythonVersion},
            {"key": "Qt", "value": self.qtVersion},
        ]

    @Slot()
    def save(self) -> None:
        self.ctx.state.update_settings(
            theme=self.theme,
            default_device=self.device,
            output_dir=self.outputDir.strip(),
        )
        self.saved.emit()
        set_status = getattr(self.ctx, "set_status", None)
        if callable(set_status):
            set_status("Settings saved")
