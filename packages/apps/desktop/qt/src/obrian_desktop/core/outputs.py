"""Centralised output allocation — collision-safe, atomic, non-destructive.

Every output-producing workflow (preprocessing, batch inference, benchmark
exports, project manifests, annotation exports) resolves its destination
through :func:`allocate_path` and writes through the atomic helpers here.

Policies (``policy`` argument):

- ``"version"`` (default): if the target exists, append ``_v2``, ``_v3``…
  Deterministic, human-readable, never overwrites.
- ``"fail"``: raise :class:`OutputExistsError` when the target exists.
- ``"replace"``: return the existing path — caller must have obtained
  explicit user confirmation first.

Atomic writes go to a ``*.tmp-*`` sibling in the same directory and are
``os.replace``d into place, so a crash never leaves a truncated file at the
final path. Temp files use a unique suffix so concurrent writers cannot
collide, and callers must clean them up on failure (the helpers do).
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any

POLICIES = ("version", "fail", "replace")

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


class OutputExistsError(FileExistsError):
    """Raised by ``policy="fail"`` allocations when the target exists."""


def safe_name(name: str, fallback: str = "output") -> str:
    """Filesystem-safe single-path-component name."""
    cleaned = _SAFE.sub("-", name.strip()).strip("-.")
    return cleaned or fallback


def _versioned(path: Path) -> Path:
    """``name.ext`` → ``name_v2.ext`` → ``name_v3.ext`` … first free slot."""
    stem, suffix = path.stem, path.suffix
    # stem may already end in _vN — split it off for a clean base
    base = re.sub(r"_v\d+$", "", stem)
    n = 2
    while True:
        candidate = path.with_name(f"{base}_v{n}{suffix}")
        if not candidate.exists():
            return candidate
        n += 1


def allocate_path(
    directory: str | Path,
    base_name: str,
    suffix: str,
    *,
    policy: str = "version",
    subdir: str | Path | None = None,
) -> Path:
    """Resolve a collision-safe destination path; creates directories.

    ``base_name`` is sanitised to a single path component; ``suffix`` is the
    file extension (leading dot optional). Returns a path that does not
    exist (unless ``policy="replace"`` and it does).

    Reservation semantics: the check is ``exists()``-based, so callers must
    write the returned path promptly — allocating twice before writing can
    hand out the same name. All in-app callers allocate immediately before
    their atomic write within a single sequential task step.
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown output policy '{policy}'")
    out_dir = Path(directory)
    if subdir is not None:
        out_dir = out_dir / str(subdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = safe_name(base_name)
    suffix = suffix if suffix.startswith(".") else f".{suffix}"
    candidate = out_dir / f"{name}{suffix}"
    if not candidate.exists():
        return candidate
    if policy == "fail":
        raise OutputExistsError(f"Output already exists: {candidate}")
    if policy == "replace":
        return candidate
    return _versioned(candidate)


def allocate_pair(
    directory: str | Path,
    base_name: str,
    suffix: str,
    *,
    sidecar_suffix: str = ".json",
    policy: str = "version",
    subdir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Allocate a primary + sidecar path pair that share one version slot.

    The sidecar name derives from the *resolved* primary, so ``_vN``
    versioning applies to both files consistently. A stale sidecar left by
    an interrupted earlier export is replaced atomically with the new
    sidecar — it is never read as belonging to a different array.
    """
    primary = allocate_path(directory, base_name, suffix, policy=policy, subdir=subdir)
    sidecar = primary.with_suffix(primary.suffix + sidecar_suffix)
    return primary, sidecar


# -- atomic writes -----------------------------------------------------------------


def _tmp_sibling(path: Path) -> Path:
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    return Path(name)


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Write ``data`` to ``path`` atomically; returns the final path."""
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_sibling(final)
    try:
        tmp.write_bytes(data)
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)
    return final


def atomic_write_text(path: str | Path, text: str, *, encoding: str = "utf-8") -> Path:
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_save_npy(path: str | Path, array: Any) -> Path:
    """``np.save`` to a temp file, then atomically move into place."""
    import numpy as np

    final = Path(path)
    if final.suffix != ".npy":
        final = final.with_suffix(".npy")
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_sibling(final)
    try:
        with tmp.open("wb") as fh:
            np.save(fh, np.asarray(array))
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)
    return final


def remove_outputs(*paths: str | Path) -> None:
    """Best-effort cleanup of files this export created (rollback on failure)."""
    for p in paths:
        try:
            Path(p).unlink(missing_ok=True)
        except OSError:
            pass


def cleanup_stale_outputs(directories: list[str | Path]) -> int:
    """Remove orphaned atomic-write temporaries from a previous session.

    Only files matching OBrian's own tmp naming — ``.<name>.*.tmp``
    siblings (``tempfile.mkstemp`` in ``_tmp_sibling``) and
    ``.<stem>.tmp.fif`` MNE-export staging files — are touched. User
    files, including anything not created by OBrian, are left alone.
    Returns the number of files removed.
    """
    import re

    patterns = (re.compile(r"^\..+\.tmp$"), re.compile(r"^\..+\.tmp\.fif$"))
    removed = 0
    for d in directories:
        try:
            directory = Path(d)
        except TypeError:
            continue
        if not directory.is_dir():
            continue
        for child in directory.iterdir():
            if not child.is_file() or not any(p.match(child.name) for p in patterns):
                continue
            try:
                child.unlink()
                removed += 1
            except OSError:
                pass
    return removed
