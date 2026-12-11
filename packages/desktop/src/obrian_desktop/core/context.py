"""Shared application context — injected into pages and services."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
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
