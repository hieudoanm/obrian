"""Structured preprocessing record.

Every adapter describes exactly how the original recording became model input.
The record is JSON-serialisable and embedded in the inference provenance —
scientifically meaningful transformations are never applied silently.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChannelSelection(BaseModel):
    """Which channels went into the model and in what order."""

    names: list[str] = Field(default_factory=list)
    count: int = 0
    # "explicit" = caller passed channels=[...]; "default" = adapter pick;
    # "all" = every channel of the picked kind.
    mode: Literal["explicit", "default", "all"] = "default"


class Windowing(BaseModel):
    """How the continuous signal was cut into model windows."""

    window_samples: int | None = None  # samples per window
    duration_s: float | None = None
    input_samples: int | None = None  # total samples presented to the cutter
    n_windows: int = 0
    # samples dropped because they did not fill a complete window
    discarded_samples: int = 0
    # "drop" = incomplete tail discarded; "pad" = padded; "keep" = sent anyway
    incomplete: Literal["drop", "pad", "keep"] = "drop"
    overlap_samples: int = 0


class Scaling(BaseModel):
    """Amplitude transformation applied per channel."""

    method: str  # e.g. "p95", "zscore", "minmax", "uv_div100", "none"
    scope: Literal["per_channel", "global", "none"] = "per_channel"
    params: dict[str, Any] = Field(default_factory=dict)


class Resampling(BaseModel):
    from_hz: float | None = None
    to_hz: float | None = None
    method: str | None = None  # e.g. "scipy.signal.resample" (FFT)
    applied: bool = False


class PreprocessingRecord(BaseModel):
    """Complete, serialisable description of adapter preprocessing."""

    resampling: Resampling = Field(default_factory=Resampling)
    scaling: Scaling | None = None
    normalization: str | None = None  # free-text detail, e.g. "z-score, clip ±15σ"
    filters: list[dict[str, Any]] = Field(default_factory=list)
    reference: str | None = None
    channels: ChannelSelection = Field(default_factory=ChannelSelection)
    windowing: Windowing = Field(default_factory=Windowing)
    geometry: str | None = None  # montage / electrode-position handling
    padding: str | None = None
    notes: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def window_stats(total_samples: int, window_samples: int, overlap: int = 0) -> Windowing:
    """Windowing stats for strided windows over ``total_samples``.

    ``window_samples`` per window, ``overlap`` shared samples between
    consecutive windows. Returns counts plus discarded tail samples.
    """
    if window_samples <= 0:
        return Windowing(
            input_samples=total_samples,
            n_windows=0,
            discarded_samples=total_samples,
        )
    stride = window_samples - overlap
    if stride <= 0:
        raise ValueError("overlap must be smaller than the window size")
    if total_samples < window_samples:
        return Windowing(
            window_samples=window_samples,
            input_samples=total_samples,
            n_windows=0,
            discarded_samples=total_samples,
            incomplete="drop",
        )
    n_windows = 1 + (total_samples - window_samples) // stride
    used = window_samples + (n_windows - 1) * stride
    return Windowing(
        window_samples=window_samples,
        input_samples=total_samples,
        n_windows=n_windows,
        discarded_samples=total_samples - used,
        overlap_samples=overlap,
        incomplete="drop",
    )
