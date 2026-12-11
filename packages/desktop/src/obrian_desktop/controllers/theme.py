"""QML-facing theme — colors exposed as properties bound by every control."""

from __future__ import annotations

from PySide6.QtCore import Property, QObject, Qt, Signal
from PySide6.QtGui import QGuiApplication

from obrian_desktop.theme.tokens import DARK, LIGHT, Palette


class Theme(QObject):
    """Palette bridge: QML binds ``theme.bg`` etc.; ``mode`` switches live.

    ``mode`` is the *requested* mode — "system" follows the OS color scheme
    and updates live when it changes.
    """

    changed = Signal()

    _MODES = ("dark", "light", "system")

    def __init__(self, mode: str = "light", parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._mode = mode if mode in self._MODES else "light"
        self._palette: Palette = self._resolve()
        app = QGuiApplication.instance()
        if app is not None:
            app.styleHints().colorSchemeChanged.connect(self._on_scheme_changed)

    def _effective(self) -> str:
        """Resolve the requested mode to a concrete palette."""
        if self._mode != "system":
            return self._mode
        app = QGuiApplication.instance()
        if app is None:
            return "light"
        if app.styleHints().colorScheme() == Qt.ColorScheme.Dark:
            return "dark"
        return "light"  # Light or Unknown

    def _resolve(self) -> Palette:
        return DARK if self._effective() == "dark" else LIGHT

    def _on_scheme_changed(self, _scheme: Qt.ColorScheme) -> None:
        if self._mode == "system":
            self._palette = self._resolve()
            self.changed.emit()

    @property
    def _p(self) -> Palette:
        return self._palette

    # -- dynamic mode ---------------------------------------------------------

    @Property(str, notify=changed)
    def mode(self) -> str:
        return self._mode

    def setMode(self, mode: str) -> None:
        mode = mode if mode in self._MODES else "light"
        if mode == self._mode:
            return
        self._mode = mode
        self._palette = self._resolve()
        self.changed.emit()

    # -- colors ---------------------------------------------------------------

    @staticmethod
    def _color_prop(name: str, notify):
        def getter(self) -> str:
            return getattr(self._p, name)

        return Property(str, getter, notify=notify)

    bg = _color_prop("bg", changed)
    sidebar_bg = _color_prop("sidebar_bg", changed)
    surface = _color_prop("surface", changed)
    surface_alt = _color_prop("surface_alt", changed)
    hover = _color_prop("hover", changed)
    text = _color_prop("text", changed)
    text_secondary = _color_prop("text_secondary", changed)
    text_muted = _color_prop("text_muted", changed)
    border = _color_prop("border", changed)
    line = _color_prop("line", changed)
    accent = _color_prop("accent", changed)
    accent_hover = _color_prop("accent_hover", changed)
    accent_pressed = _color_prop("accent_pressed", changed)
    on_accent = _color_prop("on_accent", changed)
    success = _color_prop("success", changed)
    warning = _color_prop("warning", changed)
    error = _color_prop("error", changed)
    selection = _color_prop("selection", changed)
