"""Shared figure helpers — base64 PNG encoding, lazy matplotlib."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any


def fig_b64(fig: Any) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def mpl() -> Any:
    """Lazy matplotlib import — Agg backend, pyplot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def fsaverage_dir() -> Path | None:
    """Cached fsaverage template dir, or None — never triggers a download.

    MNE stores it at ``<MNE_DATA>/MNE-fsaverage-data/fsaverage``; a custom
    ``SUBJECTS_DIR`` layout with ``fsaverage`` directly inside also counts.
    """
    mne_data = os.environ.get("MNE_DATA") or _mne_config("MNE_DATA")
    roots = []
    if mne_data:
        roots.append(Path(mne_data).expanduser())
    subjects = os.environ.get("SUBJECTS_DIR") or _mne_config("SUBJECTS_DIR")
    if subjects:
        roots.append(Path(subjects).expanduser())
    roots.append(Path.home() / "mne_data")
    for root in roots:
        for cand in (root / "MNE-fsaverage-data" / "fsaverage", root / "fsaverage"):
            if cand.is_dir():
                return cand
    return None


def _mne_config(key: str) -> str | None:
    try:
        import mne

        return mne.get_config(key)
    except Exception:
        return None
