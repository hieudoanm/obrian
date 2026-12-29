"""Shared application context — injected into pages and services."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from obrian_desktop.core.model_lifecycle import ModelLifecycle
    from obrian_desktop.core.reader import RecordingReader
    from obrian_desktop.core.sdk import DesktopSDK
    from obrian_desktop.core.state import DesktopState
    from obrian_desktop.core.workers import TaskManager


@dataclass
class DesktopContext:
    """Everything a page needs — no globals, no singletons."""

    sdk: DesktopSDK
    state: DesktopState
    tasks: TaskManager
    window: object
    # Pages may request navigation or global actions through these callbacks.
    navigate: Callable[[str], None] = lambda _key: None
    open_import_dialog: Callable[[], None] = lambda: None
    open_new_experiment: Callable[[], None] = lambda: None
    # Shared recording cache — created lazily so tests can inject a fake.
    reader: RecordingReader | None = None
    # Model lifecycle manager — user pins + task leases. Created lazily.
    models: ModelLifecycle | None = None

    def __post_init__(self) -> None:
        if self.reader is None:
            from obrian_desktop.core.reader import RecordingReader

            self.reader = RecordingReader(self.sdk)
        if self.models is None:
            from obrian_desktop.core.model_lifecycle import ModelLifecycle

            self.models = ModelLifecycle(self.sdk)
