"""Shared helpers for bounded windowed signal reads."""

from __future__ import annotations

import math
from typing import Any


def window_bounds(
    n_times: int,
    sfreq: float,
    start_s: float,
    stop_s: float | None,
    max_points: int,
):
    """(i0, i1, step) — sample range plus column-decimation factor."""
    if n_times <= 0:
        return 0, 0, 1
    i0 = max(0, min(n_times - 1, int(round(start_s * sfreq))))
    i1 = n_times if stop_s is None else min(n_times, int(round(stop_s * sfreq)))
    i1 = min(n_times, max(i0 + 1, i1))
    span = max(1, i1 - i0)
    step = max(1, math.ceil(span / max(1, max_points)))
    return i0, i1, step


def finish_window(
    arr: Any,
    names: list[str],
    sfreq: float,
    t0: float,
    step: int,
) -> dict[str, Any]:
    import numpy as np

    arr = np.asarray(arr, dtype=np.float32)
    eff = sfreq / step
    cols = arr.shape[1]
    return {
        "names": list(names)[: arr.shape[0]],
        "sfreq": float(eff),
        "t0": float(t0),
        "t1": float(t0 + cols * step / sfreq),
        "rows": int(arr.shape[0]),
        "cols": int(cols),
        "data": arr.reshape(-1).tolist(),
    }


def channel_index(n_channels: int, all_names: list[str], wanted: list[str] | None):
    import numpy as np

    if not wanted:
        return np.arange(n_channels)
    pos = {n: i for i, n in enumerate(all_names)} if all_names else {}
    idx = []
    for n in wanted:
        if n in pos and pos[n] < n_channels:
            idx.append(pos[n])
        else:
            # Fall back to chN naming used for unnamed channels.
            try:
                idx.append(int(n[2:]) if n.startswith("ch") else -1)
            except ValueError:
                idx.append(-1)
    idx = [i for i in idx if 0 <= i < n_channels]
    if not idx:
        raise ValueError("None of the selected channels exist in this recording.")
    return np.asarray(sorted(set(idx)))
