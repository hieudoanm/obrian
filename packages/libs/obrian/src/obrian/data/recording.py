"""Structured representation of a brain recording.

A BrainRecording is what adapters validate and consume. It deliberately keeps
the raw payload opaque (`data`) because different modalities need different
structures; format loaders normalise metadata around it.

Public constructors (:meth:`BrainRecording.from_file`,
:meth:`BrainRecording.from_array`, :meth:`BrainRecording.from_mne`) cover the
common entry points. Transformations (:meth:`resample`, :meth:`select_channels`,
:meth:`crop`) return new recordings and only support array-backed data —
file-backed recordings must be materialised first (e.g. via MNE) because the
runtime never silently rewrites source files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from obrian.core.exceptions import RecordingValidationError, ValidationError

if TYPE_CHECKING:
    import numpy as np

#: Modalities the registry knows about. Adapters may still reject a modality
#: they do not implement — this list only guards typos at construction time.
MODALITIES = ("eeg", "meg", "ieeg", "fnirs", "fmri")


@dataclass(frozen=True)
class ValidationFinding:
    """One structured validation observation (never raises by itself)."""

    severity: Literal["error", "warning"]
    field: str
    message: str
    action: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "field": self.field,
            "message": self.message,
            "action": self.action,
        }


class BrainRecording(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    data: Any = Field(description="Raw recording payload (e.g. file path or array)")
    modality: str
    sampling_rate: float | None = None
    channel_names: list[str] = Field(default_factory=list)
    channel_types: list[str] = Field(default_factory=list)
    # Per-channel physical units, aligned with channel_names. Populated for
    # heterogeneous recordings (e.g. mixed fNIRS HbO/HbR + EEG); `units` is
    # only the scalar summary and is None when channels disagree.
    channel_units: list[str] = Field(default_factory=list)
    # Per-channel position vectors aligned with channel_names — the MNE
    # ``chs[].loc`` layout (fNIRS source/detector coords, EEG electrode pos).
    # Required by adapters that consume geometry (GeoNIRS, MtReNIRS).
    channel_positions: list[list[float]] = Field(default_factory=list)
    units: str | None = None
    source_path: Path | None = None
    source_format: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    # -- constructors ------------------------------------------------------

    @classmethod
    def from_file(cls, path: str | Path, modality: str | None = None) -> BrainRecording:
        """Load a recording file (.fif/.edf/.npy/...). See `obrian.data.formats`."""
        from obrian.data.formats import load_recording

        return load_recording(path, modality=modality)

    @classmethod
    def from_array(
        cls,
        data: np.ndarray,
        *,
        modality: str,
        sampling_rate: float,
        channel_names: list[str] | None = None,
        channel_types: list[str] | None = None,
        channel_units: list[str] | None = None,
        channel_positions: list[list[float]] | None = None,
        units: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BrainRecording:
        """Build a recording from an in-memory array.

        Array layout follows the loader convention: the channel axis is ``-2``
        and time is the last axis — ``(n_channels, n_times)`` for 2-D,
        ``(…, n_channels, n_times)`` for 3-D, and volumetric tensors such as
        ``(X, Y, Z, n_times)`` for 4-D (volume-based fMRI models).
        """
        import numpy as np

        if not isinstance(data, np.ndarray):
            raise RecordingValidationError(
                f"from_array expects a numpy.ndarray, got {type(data).__name__}."
            )
        if data.ndim not in (2, 3, 4):
            raise RecordingValidationError(
                f"Recording array must be 2-D, 3-D or 4-D, got {data.ndim}-D."
            )
        n_ch = data.shape[-2]
        cls._check_modality(modality)
        cls._check_sampling_rate(sampling_rate)
        names = list(channel_names) if channel_names else [f"ch{i}" for i in range(n_ch)]
        if len(names) != n_ch:
            raise RecordingValidationError(
                f"channel_names has {len(names)} entries but the array has {n_ch} channels."
            )
        types = list(channel_types) if channel_types else []
        if types and len(types) != n_ch:
            raise RecordingValidationError(
                f"channel_types has {len(types)} entries but the array has {n_ch} channels."
            )
        chan_units = list(channel_units) if channel_units else []
        if chan_units and len(chan_units) != n_ch:
            raise RecordingValidationError(
                f"channel_units has {len(chan_units)} entries but the array has {n_ch} channels."
            )
        positions = [list(map(float, p)) for p in channel_positions] if channel_positions else []
        if positions and len(positions) != n_ch:
            raise RecordingValidationError(
                f"channel_positions has {len(positions)} entries but the array has {n_ch} channels."
            )
        meta = {"shape": list(data.shape), "dtype": str(data.dtype), **(metadata or {})}
        return cls(
            data=data,
            modality=modality,
            sampling_rate=float(sampling_rate),
            channel_names=names,
            channel_types=types,
            channel_units=chan_units,
            channel_positions=positions,
            units=units,
            source_format="numpy",
            metadata=meta,
        )

    @classmethod
    def from_mne(cls, raw: Any, modality: str | None = None) -> BrainRecording:
        """Build an array-backed recording from an MNE ``Raw`` object.

        Channel picks follow the file loaders (MEG+EEG+fNIRS+iEEG types);
        ``modality`` is auto-detected from channel types unless overridden.
        """
        import mne

        from obrian.data.formats import _guess_modality, _pick_channel_units, _pick_units

        if not isinstance(raw, mne.io.BaseRaw):
            raise RecordingValidationError(
                f"from_mne expects an MNE Raw object, got {type(raw).__name__}."
            )
        picks = mne.pick_types(raw.info, meg=True, eeg=True, fnirs=True, seeg=True, ecog=True)
        if len(picks) == 0:
            raise RecordingValidationError("MNE Raw has no supported data channels.")
        ch_names = [raw.ch_names[i] for i in picks]
        ch_types = [raw.get_channel_types(picks=[i])[0] for i in picks]
        detected = _guess_modality(ch_types)
        if modality is not None:
            if modality != detected:
                raise RecordingValidationError(
                    f"Modality '{modality}' conflicts with the recording, "
                    f"which looks like '{detected}'."
                )
        else:
            modality = detected
        cls._check_modality(modality)
        data = raw.get_data(picks=picks)
        ch_units = _pick_channel_units(ch_types)
        ch_positions = [[float(v) for v in raw.info["chs"][i]["loc"]] for i in picks]
        fnames = [f for f in (getattr(raw, "filenames", None) or []) if f]
        return cls(
            data=data,
            modality=modality,
            sampling_rate=float(raw.info["sfreq"]),
            channel_names=ch_names,
            channel_types=ch_types,
            channel_units=ch_units,
            channel_positions=ch_positions,
            units=_pick_units(ch_units),
            source_path=Path(fnames[0]) if fnames else None,
            source_format="mne",
            metadata={
                "n_times": int(raw.n_times),
                "duration_s": float(raw.times[-1]) if raw.n_times else 0.0,
                "mne_first_samp": int(raw.first_samp),
                **cls._ann_meta(raw),
            },
        )

    # -- inspection ---------------------------------------------------------

    @property
    def n_channels(self) -> int | None:
        """Channel count from channel metadata or array shape; None if unknown."""
        if self.channel_names:
            return len(self.channel_names)
        shape = self._array_shape()
        return shape[-2] if shape is not None else None

    @property
    def n_samples(self) -> int | None:
        """Sample count along the time axis; None if not derivable."""
        if self.metadata.get("n_times") is not None:
            return int(self.metadata["n_times"])
        shape = self._array_shape()
        return shape[-1] if shape is not None else None

    @property
    def duration(self) -> float | None:
        """Duration in seconds, or None when it cannot be derived."""
        if self.metadata.get("duration_s") is not None:
            return float(self.metadata["duration_s"])
        n, sr = self.n_samples, self.sampling_rate
        return (n / sr) if n is not None and sr else None

    @property
    def shape(self) -> tuple[int, ...] | None:
        """Array shape when derivable (``(…, channels, time)`` convention)."""
        return self._array_shape()

    @property
    def dtype(self) -> str | None:
        """Data dtype string when known (metadata or live array)."""
        if self.metadata.get("dtype"):
            return str(self.metadata["dtype"])
        import numpy as np

        return str(self.data.dtype) if isinstance(self.data, np.ndarray) else None

    @property
    def is_loaded(self) -> bool:
        """True when signal data is materialised in memory (ndarray-backed)."""
        import numpy as np

        return isinstance(self.data, np.ndarray)

    @property
    def source(self) -> Path | None:
        """Alias for ``source_path`` — the file this recording came from."""
        return self.source_path

    def info(self) -> dict[str, Any]:
        """Human/JSON-readable summary of everything known about the recording."""
        return {
            "modality": self.modality,
            "sampling_rate": self.sampling_rate,
            "n_channels": self.n_channels,
            "n_samples": self.n_samples,
            "duration_s": self.duration,
            "units": self.units,
            "channel_names": list(self.channel_names),
            "channel_types": list(self.channel_types),
            "channel_units": list(self.channel_units),
            "source_path": str(self.source_path) if self.source_path else None,
            "source_format": self.source_format,
            "metadata": dict(self.metadata),
        }

    def validate(self) -> BrainRecording:
        """Run structural checks; returns self for chaining. Raises on failure."""
        from obrian.data.formats import validate_recording

        validate_recording(self)
        n_ch = self.n_channels
        for field_name, values in (
            ("channel_types", self.channel_types),
            ("channel_units", self.channel_units),
            ("channel_positions", self.channel_positions),
        ):
            if values and n_ch is not None and len(values) != n_ch:
                raise RecordingValidationError(
                    f"{field_name} has {len(values)} entries but the recording has {n_ch} channels."
                )
        self._check_modality(self.modality)
        return self

    def findings(self) -> list[ValidationFinding]:
        """Structured validation report — errors and warnings, never raises.

        Unlike :meth:`validate` (which raises on the first hard failure),
        ``findings`` collects every problem it can detect so callers can
        present a complete picture. Signal-content checks (NaN/inf) only run
        for array-backed recordings — file-backed data is not read here.
        """
        out: list[ValidationFinding] = []

        def add(severity: Literal["error", "warning"], field: str, msg: str, action=None):
            out.append(ValidationFinding(severity, field, msg, action))

        if self.data is None:
            add("error", "data", "Recording has no data.", "load or construct with data")
        if self.modality not in MODALITIES:
            add(
                "error",
                "modality",
                f"Unknown modality '{self.modality}'.",
                f"use one of {list(MODALITIES)}",
            )
        if self.sampling_rate is None:
            add(
                "warning",
                "sampling_rate",
                "Sampling rate is unknown; duration and resampling are unreliable.",
                "set sampling_rate via sidecar metadata or from_array()",
            )
        elif not math.isfinite(self.sampling_rate) or self.sampling_rate <= 0:
            add(
                "error",
                "sampling_rate",
                f"Invalid sampling rate {self.sampling_rate}.",
                "use a positive finite number (Hz)",
            )
        n_ch = self.n_channels
        if n_ch is None:
            add(
                "warning",
                "channels",
                "Channel count cannot be determined.",
                "provide channel_names or array data",
            )
        elif n_ch <= 0:
            add("error", "channels", "Recording has no channels.")
        for field_name, values in (
            ("channel_types", self.channel_types),
            ("channel_units", self.channel_units),
            ("channel_positions", self.channel_positions),
        ):
            if values and n_ch is not None and len(values) != n_ch:
                add(
                    "error",
                    field_name,
                    f"{field_name} has {len(values)} entries but the recording "
                    f"has {n_ch} channels.",
                    "align the list with channel_names",
                )
        if self.channel_names and len(set(self.channel_names)) != len(self.channel_names):
            add(
                "warning",
                "channel_names",
                "Channel names contain duplicates.",
                "rename channels before channel-selecting",
            )
        if self.is_loaded:
            import numpy as np

            arr = self.data
            if arr.dtype.kind not in "biufc":
                add(
                    "warning",
                    "dtype",
                    f"Non-numeric dtype {arr.dtype}.",
                    "convert to a numeric dtype",
                )
            elif arr.dtype.kind == "f" and not np.isfinite(arr).all():
                add(
                    "warning",
                    "data",
                    "Signal contains NaN or infinite values.",
                    "inspect or clean the recording before inference",
                )
        return out

    # -- transformations -----------------------------------------------------
    # All return a NEW recording; the original is never mutated. Each appends
    # an entry to metadata["operations"] so provenance stays inspectable.

    def resample(
        self, sampling_rate: float, *, method: Literal["fft", "polyphase"] = "fft"
    ) -> BrainRecording:
        """Resample along the time axis. Requires array data + known rate.

        ``method="fft"`` (default) uses ``scipy.signal.resample`` — fast but
        assumes a periodic signal, so edges can ring. ``method="polyphase"``
        uses ``scipy.signal.resample_poly`` with a rational approximation of
        the rate ratio — better edge behaviour, slightly slower.
        """
        self._check_sampling_rate(sampling_rate)
        if self.sampling_rate is None:
            raise RecordingValidationError("Cannot resample: sampling_rate is unknown.")
        arr = self._require_array("resample")
        try:
            import scipy.signal as sig
        except ImportError as e:
            raise ValidationError("Resampling requires SciPy.") from e
        n_times = arr.shape[-1]
        if method == "fft":
            n_new = max(1, int(round(n_times * sampling_rate / self.sampling_rate)))
            new_data = sig.resample(arr, n_new, axis=-1)
        elif method == "polyphase":
            from fractions import Fraction

            ratio = Fraction(sampling_rate / self.sampling_rate).limit_denominator(1000)
            new_data = sig.resample_poly(arr, ratio.numerator, ratio.denominator, axis=-1)
        else:
            raise RecordingValidationError(
                f"Unknown resample method '{method}'. Use 'fft' or 'polyphase'."
            )
        out = self._transformed(
            data=new_data,
            sampling_rate=float(sampling_rate),
            op={
                "op": "resample",
                "method": method,
                "from_hz": self.sampling_rate,
                "to_hz": float(sampling_rate),
            },
        )
        anns = self._adjust_annotations_resample(sampling_rate)
        if anns is not None:
            out = out.model_copy(update={"metadata": {**out.metadata, "annotations": anns}})
        return out

    def _adjust_annotations_resample(self, to_hz: float) -> list[dict[str, Any]] | None:
        """Scale annotation times by the sampling-rate ratio."""
        anns = (self.metadata or {}).get("annotations")
        if not anns or not self.sampling_rate:
            return None
        scale = float(to_hz) / float(self.sampling_rate)
        return [
            {
                **a,
                "onset_s": float(a.get("onset_s", 0.0)) * scale,
                "duration_s": float(a.get("duration_s", 0.0)) * scale,
            }
            for a in anns
        ]

    def select_channels(self, names: list[str]) -> BrainRecording:
        """Keep only the named channels. Order follows `names`."""
        arr = self._require_array("select_channels")
        if not self.channel_names:
            raise RecordingValidationError(
                "select_channels needs channel_names metadata; the recording has none."
            )
        unknown = [n for n in names if n not in self.channel_names]
        if unknown:
            raise RecordingValidationError(
                f"Unknown channel(s): {unknown}. Available: {self.channel_names}"
            )
        idx = [self.channel_names.index(n) for n in names]
        import numpy as np

        new_data = np.take(arr, idx, axis=-2)

        def _subset(values: list[str]) -> list[str]:
            if not values or len(values) != len(self.channel_names):
                return []
            return [values[i] for i in idx]

        return self._transformed(
            data=new_data,
            op={"op": "select_channels", "channels": list(names)},
            channel_names=[self.channel_names[i] for i in idx],
            channel_types=_subset(self.channel_types),
            channel_units=_subset(self.channel_units),
        )

    def crop(self, start: float = 0.0, stop: float | None = None) -> BrainRecording:
        """Keep samples in [start, stop) seconds. ``stop=None`` keeps the end."""
        arr = self._require_array("crop")
        if self.sampling_rate is None:
            raise RecordingValidationError("Cannot crop: sampling_rate is unknown.")
        n = arr.shape[-1]
        i0 = max(0, min(n, int(round(start * self.sampling_rate))))
        i1 = n if stop is None else max(i0, min(n, int(round(stop * self.sampling_rate))))
        if i1 <= i0:
            raise RecordingValidationError(
                f"Empty crop: [{start}, {stop}) s on {n} samples @ {self.sampling_rate} Hz."
            )
        new_data = arr[..., i0:i1]
        out = self._transformed(
            data=new_data,
            op={"op": "crop", "start_s": start, "stop_s": stop},
        )
        anns = self._adjust_annotations_crop(start, stop)
        if anns is not None:
            out = out.model_copy(update={"metadata": {**out.metadata, "annotations": anns}})
        return out

    def _adjust_annotations_crop(
        self, start: float, stop: float | None
    ) -> list[dict[str, Any]] | None:
        """Shift annotations into crop-relative time; drop those outside."""
        anns = (self.metadata or {}).get("annotations")
        if not anns:
            return None
        end = stop if stop is not None else self.duration
        out = []
        for a in anns:
            o = float(a.get("onset_s", 0.0)) - start
            d = float(a.get("duration_s", 0.0))
            # keep annotations overlapping [start, end)
            if o + d <= 0 or o >= (end - start if end is not None else float("inf")):
                continue
            out.append(
                {
                    **a,
                    "onset_s": max(0.0, o),
                    "duration_s": min(d, (end - start) - max(0.0, o)) if end is not None else d,
                }
            )
        return out

    @staticmethod
    def _ann_meta(raw: Any) -> dict[str, Any]:
        try:
            from obrian.data.formats import _annotations

            anns = _annotations(raw)
            return {"annotations": anns} if anns else {}
        except Exception:
            return {}

    # -- internals ------------------------------------------------------------

    @staticmethod
    def _check_modality(modality: str) -> None:
        if not isinstance(modality, str) or not modality:
            raise RecordingValidationError("modality must be a non-empty string.")
        if modality not in MODALITIES:
            raise RecordingValidationError(
                f"Unknown modality '{modality}'. Known: {list(MODALITIES)}."
            )

    @staticmethod
    def _check_sampling_rate(sampling_rate: float) -> None:
        if (
            not isinstance(sampling_rate, (int, float))
            or isinstance(sampling_rate, bool)
            or not math.isfinite(sampling_rate)
            or sampling_rate <= 0
        ):
            raise RecordingValidationError(
                f"sampling_rate must be a positive finite number, got {sampling_rate!r}."
            )

    def _array_shape(self) -> tuple[int, ...] | None:
        import numpy as np

        if isinstance(self.data, np.ndarray):
            return tuple(self.data.shape)
        shape = self.metadata.get("shape")
        return tuple(shape) if shape else None

    def _require_array(self, op: str) -> np.ndarray:
        import numpy as np

        if not isinstance(self.data, np.ndarray):
            raise RecordingValidationError(
                f"{op}() requires array-backed data; this recording wraps "
                f"{type(self.data).__name__} (source: {self.source_path or self.source_format}). "
                "Load the data into an array first (e.g. via MNE or numpy)."
            )
        return self.data

    def _transformed(self, *, data: Any, op: dict[str, Any], **fields: Any) -> BrainRecording:
        import numpy as np

        from obrian import __version__

        meta = dict(self.metadata)
        meta["operations"] = [
            *meta.get("operations", []),
            {
                **op,
                "recorded_at": datetime.now(UTC).isoformat(),
                "obrian_version": __version__,
                "input_shape": list(self.shape) if self.shape else None,
                "output_shape": list(data.shape) if isinstance(data, np.ndarray) else None,
                "input_sampling_rate": self.sampling_rate,
                "output_sampling_rate": fields.get("sampling_rate", self.sampling_rate),
            },
        ]
        if isinstance(data, np.ndarray):
            meta["shape"] = list(data.shape)
            meta["dtype"] = str(data.dtype)
        # n_times/duration_s describe the ORIGINAL file — drop stale values.
        for stale in ("n_times", "duration_s"):
            meta.pop(stale, None)
        update = {"data": data, "metadata": meta, **fields}
        return self.model_copy(update=update)
