"""Shared ``.npz`` array selection — never silently pick ``files[0]``.

A multi-array archive is ambiguous: the intended signal could be any of
them. Selection order:

1. Explicit ``key`` argument.
2. ``"array"`` key in the recording's ``<file>.json`` sidecar.
3. Exactly one array → unambiguous, use it.
4. Otherwise raise :class:`AmbiguousArrayError` listing every array's
   name, shape and dtype so the user can disambiguate via the sidecar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class AmbiguousArrayError(ValueError):
    """Raised when a multi-array ``.npz`` has no unambiguous selection."""


def npz_inventory(path: str | Path) -> dict[str, tuple[tuple[int, ...], str]]:
    """``{name: (shape, dtype)}`` for every array in the archive."""
    with np.load(path) as z:
        return {name: (tuple(z[name].shape), str(z[name].dtype)) for name in z.files}


def select_array(path: str | Path, key: str | None = None) -> np.ndarray:
    """Return the chosen array from ``path`` (.npy or .npz).

    For ``.npy`` the array itself is returned (may be a memmap). For
    ``.npz`` see module docstring for the selection rules.
    """
    p = Path(path)
    if p.suffix.lower() != ".npz":
        return np.load(p, mmap_mode="r") if p.suffix.lower() == ".npy" else np.load(p)
    if key is None:
        key = _sidecar_key(p)
    with np.load(p) as z:
        if key is not None:
            if key not in z.files:
                raise ValueError(
                    f"{p.name}: array '{key}' not found. Available: {', '.join(z.files)}"
                )
            return np.asarray(z[key])
        if len(z.files) == 1:
            return np.asarray(z[z.files[0]])
        inventory = ", ".join(f"{n} {z[n].shape} {z[n].dtype}" for n in z.files)
        raise AmbiguousArrayError(
            f"{p.name} contains {len(z.files)} arrays ({inventory}) — cannot "
            'tell which is the signal. Add an \'"array": "<name>"\' key to '
            f"{p.name}.json or pass an explicit array key."
        )


def _sidecar_key(path: Path) -> str | None:
    sidecar = path.with_suffix(path.suffix + ".json")
    if not sidecar.is_file():
        return None
    import json

    try:
        meta = json.loads(sidecar.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    key = meta.get("array") if isinstance(meta, dict) else None
    return str(key) if key else None


def array_meta(path: str | Path) -> dict[str, Any]:
    """Inspection-friendly summary for multi-array archives."""
    p = Path(path)
    if p.suffix.lower() != ".npz":
        return {}
    try:
        inv = npz_inventory(p)
        return {"arrays": {n: {"shape": list(s), "dtype": d} for n, (s, d) in inv.items()}}
    except Exception:
        return {}
