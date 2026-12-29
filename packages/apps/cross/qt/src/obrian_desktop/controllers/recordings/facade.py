"""RecordingsController facade — composes the recordings controller suite.

Preserves the monolithic controller's surface: every QML signal is mirrored,
slots forward to the owning controller, and unknown attributes delegate to
the sub-controllers so Python callers (tests) keep working unchanged.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Signal

from obrian_desktop.controllers.recordings.annotations import AnnotationController
from obrian_desktop.controllers.recordings.comparison import ComparisonController
from obrian_desktop.controllers.recordings.derive import DeriveController
from obrian_desktop.controllers.recordings.detail import DetailController
from obrian_desktop.controllers.recordings.integrity import IntegrityController
from obrian_desktop.controllers.recordings.library import LibraryController
from obrian_desktop.controllers.recordings.operations import OperationsController
from obrian_desktop.controllers.recordings.session import RecordingSession, TaskRouter
from obrian_desktop.controllers.recordings.signal_view import SignalController
from obrian_desktop.controllers.recordings.slots import FacadeSlotsMixin
from obrian_desktop.controllers.recordings.spatial import SpatialController
from obrian_desktop.controllers.recordings.transfer import TransferController
from obrian_desktop.core.context import DesktopContext


class RecordingsController(FacadeSlotsMixin, QObject):
    """Facade preserving the monolithic controller's QML/Python surface."""

    itemsChanged = Signal()
    detailChanged = Signal()
    findingsChanged = Signal()
    channelsChanged = Signal()
    viewerChanged = Signal()
    eventsChanged = Signal()
    spatialChanged = Signal()
    metadataChanged = Signal()
    comparisonChanged = Signal()
    importProbeReady = Signal(str, str, str, str, str, str)
    importRequested = Signal()
    importBatchDone = Signal(int, int)
    errorOccurred = Signal(str)
    removeRequested = Signal(str)
    locateRequested = Signal(str)
    exportRequested = Signal(str, str, str)
    bidsExportRequested = Signal()
    comparePickerRequested = Signal()
    relinkRequested = Signal(str)
    deriveDialogRequested = Signal()

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.session = RecordingSession()
        router = TaskRouter(ctx.tasks)

        library = LibraryController(ctx, self.session)
        signal = SignalController(ctx, self.session, router)
        detail = DetailController(ctx, self.session, router, on_data_loaded=signal.on_data_loaded)
        annotations = AnnotationController(ctx, self.session)
        spatial = SpatialController(ctx, self.session)
        comparison = ComparisonController(ctx, self.session)
        operations = OperationsController(
            ctx,
            self.session,
            router,
            on_library_changed=library.refresh,
            detail=detail,
        )
        transfer = TransferController(
            ctx,
            self.session,
            router,
            on_library_changed=library.refresh,
            detail=detail,
        )
        derive = DeriveController(ctx, self.session, router)
        integrity = IntegrityController(ctx, self.session, on_library_changed=library.refresh)

        self._ctls: list[QObject] = [
            library,
            signal,
            detail,
            annotations,
            spatial,
            comparison,
            operations,
            transfer,
            derive,
            integrity,
        ]
        for ctl in self._ctls:
            changed = getattr(ctl, "on_session_changed", None)
            if changed is not None:
                self.session.changed.connect(changed)
        self._wire_signals()

    # ------------------------------------------------------------- wiring

    def _wire_signals(self) -> None:
        lib, sig, det = self._ctls[0], self._ctls[1], self._ctls[2]
        ann, spa, cmp_, ops = self._ctls[3], self._ctls[4], self._ctls[5], self._ctls[6]
        tr, drv = self._ctls[7], self._ctls[8]
        lib.itemsChanged.connect(self.itemsChanged)
        det.detailChanged.connect(self.detailChanged)
        det.findingsChanged.connect(self.findingsChanged)
        det.channelsChanged.connect(self.channelsChanged)
        det.metadataChanged.connect(self.metadataChanged)
        sig.viewerChanged.connect(self.viewerChanged)
        drv.estimateChanged.connect(self.viewerChanged)
        ann.eventsChanged.connect(self.eventsChanged)
        spa.spatialChanged.connect(self.spatialChanged)
        cmp_.comparisonChanged.connect(self.comparisonChanged)
        cmp_.comparePickerRequested.connect(self.comparePickerRequested)
        tr.importRequested.connect(self.importRequested)
        tr.importProbeReady.connect(self.importProbeReady)
        tr.importBatchDone.connect(self.importBatchDone)
        tr.exportRequested.connect(self.exportRequested)
        tr.bidsExportRequested.connect(self.bidsExportRequested)
        ops.removeRequested.connect(self.removeRequested)
        ops.locateRequested.connect(self.locateRequested)
        ops.relinkRequested.connect(self.relinkRequested)
        drv.deriveDialogRequested.connect(self.deriveDialogRequested)
        self.session.errorOccurred.connect(self.errorOccurred)

    def context_properties(self) -> dict[str, object]:
        """Granular controllers exposed to QML under ``recordings*`` names."""
        return {
            "recordingsLibrary": self._ctls[0],
            "recordingsDetail": self._ctls[2],
            "recordingsSignal": self._ctls[1],
            "recordingsAnnotations": self._ctls[3],
            "recordingsSpatial": self._ctls[4],
            "recordingsCompare": self._ctls[5],
            "recordingsOps": self._ctls[6],
            "recordingsTransfer": self._ctls[7],
            "recordingsDerive": self._ctls[8],
            "recordingsIntegrity": self._ctls[9],
        }

    # ------------------------------------------------------------- delegation

    def __getattr__(self, name: str) -> Any:
        """Delegate unknown attributes (properties, slots) to sub-controllers."""
        ctls = self.__dict__.get("_ctls")
        if ctls is None:
            raise AttributeError(name)
        for ctl in ctls:
            if hasattr(ctl, name):
                return getattr(ctl, name)
        raise AttributeError(name)
