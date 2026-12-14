"""Shared figure helpers — base64 PNG encoding, lazy matplotlib."""

from __future__ import annotations

import base64
import io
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
