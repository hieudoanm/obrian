"""Model lifecycle actions — install / load / remove (ModelsController mixin)."""

from __future__ import annotations

from PySide6.QtCore import Slot


class LifecycleMixin:
    """Install/load/remove slots — expects ctx/_current/_pending_action."""

    def _busy(self) -> bool:
        return self._pending_action is not None

    @Slot()
    def install(self) -> None:
        m = self._current
        if m is None:
            return
        self.ctx.state.log("model_install_started", f"Installing {m.id}")
        self._run(
            f"Installing {m.id}",
            lambda: self.ctx.sdk.pull(m.id),
            lambda _r: (
                self.ctx.state.log("model_installed", f"Installed {m.id}"),
                self._set_status(f"Installed {m.id}"),
            ),
        )

    @Slot()
    def loadToggle(self) -> None:
        m = self._current
        if m is None:
            return
        loaded = m.id in self.ctx.sdk.loaded_ids()
        device = self.ctx.state.settings.default_device or "auto"
        if loaded:
            self._run(
                f"Unloading {m.id}",
                lambda: self.ctx.models.unload_for_user(m.id),
                lambda _r: self._set_status(f"Unloaded {m.id}"),
            )
        else:
            self._run(
                f"Loading {m.id} on {device}",
                lambda: self.ctx.models.load_for_user(m.id, device=device),
                lambda _r: self._set_status(f"Loaded {m.id}"),
                on_fail=lambda msg: self.errorOccurred.emit(f"Load failed: {msg}"),
            )

    @Slot()
    def requestRemove(self) -> None:
        m = self._current
        if m is not None:
            self.removeRequested.emit(m.id)

    @Slot()
    def confirmRemove(self) -> None:
        m = self._current
        if m is None:
            return
        self._run(
            f"Removing {m.id}",
            lambda: self.ctx.sdk.remove(m.id),
            lambda _r: self._set_status(f"Removed {m.id}"),
        )
