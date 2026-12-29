"""Spatial helpers — channel position normalisation."""

from __future__ import annotations

import math


def positions_2d(channel_positions: list[list[float]] | None) -> list[dict[str, float]]:
    """Normalise channel position vectors to ``{x, y, z}`` head coordinates.

    Accepts either full MNE ``loc`` vectors (first three elements are the
    position) or plain ``[x, y, z]`` triples (as stored by ``inspect_file``).
    The caller projects to 2-D for display; z is kept for colouring/depth.
    """
    out: list[dict[str, float]] = []
    for loc in channel_positions or []:
        if not isinstance(loc, (list, tuple)) or len(loc) < 3:
            continue
        try:
            x, y, z = float(loc[0]), float(loc[1]), float(loc[2])
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x, y, z)):
            continue
        out.append({"x": x, "y": y, "z": z})
    return out
