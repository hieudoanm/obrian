"""Overview page controller — environment metrics + recent activity."""

from __future__ import annotations

import datetime
from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.core.context import DesktopContext


class OverviewController(QObject):
    changed = Signal()

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx

    # -- data -----------------------------------------------------------------

    @staticmethod
    def _metrics(ctx: DesktopContext) -> dict[str, Any]:
        installed = recordings = results = 0
        device = "unknown"
        try:
            installed = len(ctx.sdk.installed_ids())
        except Exception:
            pass
        try:
            recordings = len(ctx.state.recordings)
        except Exception:
            pass
        try:
            results = len(list(ctx.sdk.runtime.config.results_dir.glob("*.obrian")))
        except Exception:
            pass
        try:
            device = ctx.sdk.status().get("device", "unknown")
        except Exception:
            pass
        return {
            "installed": installed,
            "recordings": recordings,
            "results": results,
            "device": device,
        }

    @Property(int, notify=changed)
    def installedCount(self) -> int:
        return self._metrics(self.ctx)["installed"]

    @Property(int, notify=changed)
    def recordingCount(self) -> int:
        return self._metrics(self.ctx)["recordings"]

    @Property(int, notify=changed)
    def resultCount(self) -> int:
        return self._metrics(self.ctx)["results"]

    @Property(str, notify=changed)
    def device(self) -> str:
        return self._metrics(self.ctx)["device"]

    @Property(bool, notify=changed)
    def isEmpty(self) -> bool:
        m = self._metrics(self.ctx)
        return not self.ctx.state.activity and m["installed"] == 0 and m["recordings"] == 0

    @Property(list, notify=changed)
    def activity(self) -> list[dict[str, str]]:
        out = []
        for i, item in enumerate(self.ctx.state.activity[:8]):
            when = datetime.datetime.fromtimestamp(item.at).strftime("%b %d, %H:%M")
            out.append({"text": item.text, "when": when, "alt": bool(i % 2)})
        return out

    @Slot()
    def refresh(self) -> None:
        m = self._metrics(self.ctx)
        set_status = getattr(self.ctx, "set_status", None)
        if callable(set_status):
            set_status(
                f"{m['installed']} models installed · {m['recordings']} recordings · "
                f"device {m['device']}"
            )
        self.changed.emit()

    # -- navigation helpers ----------------------------------------------------

    @Slot(str)
    def goTo(self, page: str) -> None:
        nav = getattr(self.ctx, "navigate", None)
        if callable(nav):
            nav(page)
