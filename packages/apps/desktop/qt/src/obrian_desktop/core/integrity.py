"""File integrity helpers — checksums and existence probes.

Checksums are computed lazily (SHA-256, streamed) and cached on the
``RecordingEntry``; verification compares the stored digest against a fresh
hash so moved/edited files are detected honestly.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20  # 1 MiB


def sha256_file(path: str | Path) -> str:
    """Streamed SHA-256 hex digest of ``path``. Raises OSError on failure."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def file_stamp(path: str | Path) -> tuple[int, float] | None:
    """(size, mtime) stamp for cheap change detection; None if unreadable."""
    try:
        st = Path(path).stat()
        return (st.st_size, st.st_mtime)
    except OSError:
        return None


def verify_entry(entry: Any, compute: bool = True) -> dict[str, Any]:
    """Integrity report for one library entry.

    Returns ``{exists, checksum, changed, error}`` — ``changed`` is True when
    a stored checksum no longer matches the file on disk.
    """
    p = Path(entry.path)
    out: dict[str, Any] = {"exists": p.is_file(), "checksum": "", "changed": False}
    if not out["exists"]:
        return out
    try:
        digest = sha256_file(p) if compute else ""
    except OSError as e:
        out["error"] = str(e)
        return out
    out["checksum"] = digest
    stored = getattr(entry, "checksum", "") or ""
    if stored and digest and stored != digest:
        out["changed"] = True
    return out


def probe_file(path: str | Path) -> dict[str, Any]:
    """Cheap resource status — existence/accessibility, no hashing.

    Statuses: ``present`` | ``missing`` | ``inaccessible`` | ``error``.
    Distinct from ``verify_entry`` (which hashes contents): use this for
    registry/status displays where a full checksum would be wasteful.
    """
    p = Path(path)
    try:
        st = p.stat()
    except FileNotFoundError:
        return {"status": "missing", "exists": False}
    except PermissionError:
        return {"status": "inaccessible", "exists": False}
    except OSError as e:
        return {"status": "error", "exists": False, "error": str(e)}
    return {
        "status": "present",
        "exists": True,
        "is_file": p.is_file(),
        "size": st.st_size,
        "mtime": st.st_mtime,
    }
