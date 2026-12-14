"""Recording Explorer controllers — one QObject per responsibility.

:class:`RecordingsController` (in ``facade.py``) composes the suite and is
what ``app.py`` registers as ``recordingsCtl``; the granular controllers are
exposed to QML via ``context_properties()``.
"""

from obrian_desktop.controllers.recordings.annotations import AnnotationController
from obrian_desktop.controllers.recordings.comparison import ComparisonController
from obrian_desktop.controllers.recordings.derive import DeriveController
from obrian_desktop.controllers.recordings.detail import DetailController
from obrian_desktop.controllers.recordings.facade import RecordingsController
from obrian_desktop.controllers.recordings.integrity import IntegrityController
from obrian_desktop.controllers.recordings.library import LibraryController
from obrian_desktop.controllers.recordings.operations import OperationsController
from obrian_desktop.controllers.recordings.session import RecordingSession, TaskRouter
from obrian_desktop.controllers.recordings.signal_view import SignalController
from obrian_desktop.controllers.recordings.spatial import SpatialController
from obrian_desktop.controllers.recordings.transfer import TransferController

__all__ = [
    "AnnotationController",
    "ComparisonController",
    "DeriveController",
    "IntegrityController",
    "DetailController",
    "LibraryController",
    "OperationsController",
    "RecordingsController",
    "RecordingSession",
    "SignalController",
    "SpatialController",
    "TaskRouter",
    "TransferController",
]
