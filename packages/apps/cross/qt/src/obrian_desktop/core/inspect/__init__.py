"""Recording inspection — metadata reads, windowed data access, events.

Everything here is *lazy*: inspecting a file never materialises its signal
data, and windowed reads return at most a bounded, decimated slice. The
format coverage intentionally mirrors ``obrian.data.formats`` — the SDK stays
the authority on what can be loaded; this package only answers "what is this
file?" and "give me this slice" cheaply enough for interactive use.
"""

from obrian_desktop.core.inspect.common import SUPPORTED_SUFFIXES
from obrian_desktop.core.inspect.events import file_events
from obrian_desktop.core.inspect.meta import inspect_file
from obrian_desktop.core.inspect.spatial import positions_2d
from obrian_desktop.core.inspect.window import extract_window, read_window

__all__ = [
    "SUPPORTED_SUFFIXES",
    "extract_window",
    "file_events",
    "inspect_file",
    "positions_2d",
    "read_window",
]
