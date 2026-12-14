"""Studio interactive signal viewer — windowed reads + event overlay.

Wraps ``core.inspect.read_window``/``file_events`` for the QML signal
canvas: bounded decimated windows, channel names, effective sfreq and
event markers inside the visible range. Runs on worker threads only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

MAX_VIEW_POINTS = 6000
MAX_VIEW_CHANNELS = 16
MAX_ALL_CHANNELS = 256
MAX_EVENTS = 200

_SIGNAL_SUFFIXES = {
    ".npy",
    ".npz",
    ".fif",
    ".edf",
    ".bdf",
    ".vhdr",
    ".snirf",
    ".nir",
    ".hdr",
}


def is_signal_file(path: str | Path) -> bool:
    """Cheap suffix check — actual readability is verified on load."""
    p = Path(path)
    if p.suffix.lower() in _SIGNAL_SUFFIXES:
        return True
    if p.suffix.lower() in (".npy", ".npz"):
        from obrian_desktop.core.inspect import inspect_file

        try:
            meta = inspect_file(p)
        except Exception:
            return False
        return bool(meta.get("ok") and meta.get("sfreq"))
    return False


def signal_window(
    path: str | Path,
    *,
    start_s: float = 0.0,
    stop_s: float | None = None,
    channel_names: list[str] | None = None,
    max_points: int = MAX_VIEW_POINTS,
) -> dict[str, Any]:
    """Decimated channel×time window + events overlapping ``[start, stop)``.

    Returns ``{ok, names, sfreq, t0, t1, rows, cols, data, events,
    duration_s, error}`` — ``data`` is a flat row-major float32 list.
    Never raises; failures come back as ``{"ok": False, "error": ...}``.
    """
    from obrian_desktop.core.inspect import file_events, inspect_file, read_window

    all_names: list[str] = []
    try:
        meta = inspect_file(path)
        all_names = list(meta.get("channel_names") or [])[:MAX_ALL_CHANNELS]
    except Exception:
        pass
    if channel_names is None:
        channel_names = all_names[:MAX_VIEW_CHANNELS] or None
    try:
        win = read_window(
            path,
            start_s=start_s,
            stop_s=stop_s,
            channel_names=channel_names,
            max_points=max_points,
        )
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    events = [
        {
            "t": e["onset_s"],
            "duration": e.get("duration_s", 0.0),
            "label": e.get("description") or e.get("kind", "event"),
        }
        for e in file_events(path)
        if stop_s is None or e["onset_s"] < stop_s
    ][:MAX_EVENTS]
    return {
        "ok": True,
        "names": win.get("names") or [],
        "all_names": all_names,
        "sfreq": win.get("sfreq"),
        "t0": win.get("t0", start_s),
        "t1": win.get("t1"),
        "rows": win.get("rows", 0),
        "cols": win.get("cols", 0),
        "data": win.get("data") or [],
        "events": events,
        "duration_s": _duration(path, win),
    }


def _duration(path: Path, win: dict[str, Any]) -> float | None:
    try:
        from obrian_desktop.core.inspect import inspect_file

        meta = inspect_file(path)
        if meta.get("duration_s"):
            return float(meta["duration_s"])
    except Exception:
        pass
    t1 = win.get("t1")
    return float(t1) if isinstance(t1, (int, float)) else None
