"""QML slot forwards for the RecordingsController facade."""

from __future__ import annotations

from PySide6.QtCore import Slot


class FacadeSlotsMixin:
    """Slot surface — expects ``self._ctls`` (sub-controller list)."""

    @Slot()
    def refresh(self) -> None:
        self._ctls[0].refresh()

    @Slot()
    def requestImport(self) -> None:
        self._ctls[7].requestImport()

    @Slot(str)
    def probeImport(self, path: str) -> None:
        self._ctls[7].probeImport(path)

    @Slot()
    def confirmImport(self) -> None:
        self._ctls[7].confirmImport()

    @Slot("QVariantList")
    def importPaths(self, paths: list[str]) -> None:
        self._ctls[7].importPaths(paths)

    @Slot()
    def requestExportMetadata(self) -> None:
        self._ctls[7].requestExportMetadata()

    @Slot()
    def requestExportAnnotations(self) -> None:
        self._ctls[7].requestExportAnnotations()

    @Slot(str)
    def confirmExport(self, dest: str) -> None:
        self._ctls[7].confirmExport(dest)

    @Slot()
    def requestExportBids(self) -> None:
        self._ctls[7].requestExportBids()

    @Slot(str)
    def exportBidsDerivative(self, dest: str) -> None:
        self._ctls[7].exportBidsDerivative(dest)

    @Slot()
    def requestDerive(self) -> None:
        self._ctls[8].requestDerive()

    @Slot(str)
    def confirmDerive(self, dest: str) -> None:
        self._ctls[8].confirmDerive(dest)

    @Slot()
    def confirmRemove(self) -> None:
        self._ctls[6].confirmRemove()

    @Slot()
    def requestRelink(self) -> None:
        self._ctls[6].requestRelink()

    @Slot(str)
    def confirmRelink(self, path: str) -> None:
        self._ctls[6].confirmRelink(path)

    @Slot()
    def verifyFiles(self) -> None:
        self._ctls[9].verifyFiles()

    @Slot()
    def pruneMissing(self) -> None:
        self._ctls[9].pruneMissing()
