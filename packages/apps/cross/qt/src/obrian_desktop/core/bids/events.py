"""BIDS ``*_events.tsv`` writer for user annotations."""

from __future__ import annotations

import re
from typing import Any

_MAX_TRIAL_TYPE = 64


def _cell(text: str) -> str:
    return re.sub(r"[\t\r\n]+", " ", text).strip()


def annotations_to_events_tsv(
    annotations: list[dict[str, Any]], *, sfreq: float | None = None
) -> str:
    """Serialise annotations to BIDS events.tsv (onset/duration in seconds).

    ``trial_type`` carries the annotation text (sanitised, truncated);
    ``sample`` is emitted only when ``sfreq`` is known.
    """
    header = ["onset", "duration", "trial_type", "value"]
    if sfreq:
        header.append("sample")
    lines = ["\t".join(header)]
    for a in annotations:
        onset = a.get("onset_s")
        if onset is None:
            continue
        duration = a.get("duration_s") or 0.0
        trial = _cell(str(a.get("text") or ""))[:_MAX_TRIAL_TYPE] or "event"
        row = [
            f"{float(onset):.6f}",
            f"{float(duration):.6f}",
            trial,
            "",
        ]
        if sfreq:
            row.append(str(int(round(float(onset) * float(sfreq)))))
        lines.append("\t".join(row))
    return "\n".join(lines) + "\n"
