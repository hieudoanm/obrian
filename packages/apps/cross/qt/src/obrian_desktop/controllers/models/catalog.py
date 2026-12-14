"""Model catalogue — list, search, filter, sort (ModelsController mixin)."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Slot

from obrian_desktop.controllers.models.cards import MODALITIES, _manifest_card, _params_of


class CatalogMixin:
    """Catalogue state + slots — expects ctx/_manifests/_current/_sort/etc."""

    def _models_list(self) -> list[dict[str, Any]]:
        installed = self.ctx.sdk.installed_ids()
        loaded = set(self.ctx.sdk.loaded_ids())
        out = []
        for m in self._visible():
            state = (
                "loaded" if m.id in loaded else "installed" if m.id in installed else "available"
            )
            out.append(_manifest_card(m, state))
        return out

    def _count_text(self) -> str:
        return f"Found {len(self._visible())} / {len(self._manifests)} models"

    def _empty_text(self) -> str:
        return "No models match your filters."

    def _modalities_list(self) -> list[str]:
        return [""] + MODALITIES

    def _status_filters_list(self) -> list[str]:
        return ["all", "installed", "not_installed"]

    def _visible(self) -> list[Any]:
        query = self._query.strip().lower()
        installed = self.ctx.sdk.installed_ids()
        out = []
        for m in self._manifests:
            if self._modality and self._modality not in (m.modalities or []):
                continue
            is_installed = m.id in installed
            if self._status_filter == "installed" and not is_installed:
                continue
            if self._status_filter == "not_installed" and is_installed:
                continue
            if query:
                hay = " ".join(
                    [m.id, m.name or "", m.provider or "", m.description or ""]
                    + list(m.modalities or [])
                    + list(m.capabilities or [])
                ).lower()
                if query not in hay:
                    continue
            out.append(m)
        if self._sort == "params":
            out.sort(key=_params_of, reverse=True)
        else:
            out.sort(key=lambda m: (m.name or m.id).lower())
        return out

    @Slot()
    def refresh(self) -> None:
        try:
            self._manifests = self.ctx.sdk.list_models(self._query.strip())
            self._catalog_error = ""
        except Exception as e:
            self._manifests = []
            self._catalog_error = str(e)
            self.errorOccurred.emit(f"Model catalogue unavailable: {e}")
        set_status = getattr(self.ctx, "set_status", None)
        if callable(set_status):
            set_status(f"{len(self._manifests)} models")
        self.modelsChanged.emit()
        if self._current is not None:
            self._emit_detail()

    @Slot(str)
    def setSearchText(self, text: str) -> None:
        self._query = text
        self.refresh()

    @Slot(str)
    def setSort(self, key: str) -> None:
        self._sort = key
        self.modelsChanged.emit()

    @Slot(str)
    def setModality(self, mod: str) -> None:
        self._modality = mod
        self.modelsChanged.emit()

    @Slot(str)
    def setStatusFilter(self, key: str) -> None:
        self._status_filter = key
        self.modelsChanged.emit()

    @Slot()
    def clearFilters(self) -> None:
        self._query = ""
        self._modality = ""
        self._status_filter = "all"
        self._sort = "name"
        self.refresh()
