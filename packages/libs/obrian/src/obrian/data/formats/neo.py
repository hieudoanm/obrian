"""Neo-backed acquisition-format ingestion (Blackrock, Neuralynx, Plexon).

These are how clinical and animal electrophysiology data actually exist in
the world. python-neo reads the proprietary binaries; the loader flattens
exactly one segment into an in-memory array-backed BrainRecording — never
silently concatenating segments — and rescales to volts honestly, keeping
the native unit in metadata. Modality defaults to iEEG: these formats carry
no channel-type metadata, so nothing stronger can be claimed.
"""

from __future__ import annotations

from pathlib import Path

from obrian.core.exceptions import ValidationError
from obrian.data.recording import BrainRecording

#: extension -> (neo IO class name, human label)
_NEO_READERS = {
    ".ns1": ("BlackrockIO", "Blackrock"),
    ".ns2": ("BlackrockIO", "Blackrock"),
    ".ns3": ("BlackrockIO", "Blackrock"),
    ".ns4": ("BlackrockIO", "Blackrock"),
    ".ns5": ("BlackrockIO", "Blackrock"),
    ".ns6": ("BlackrockIO", "Blackrock"),
    ".nev": ("BlackrockIO", "Blackrock"),
    ".plx": ("PlexonIO", "Plexon"),
    ".ncs": ("NeuralynxIO", "Neuralynx"),
}


def load_neo(path: Path, modality: str | None) -> BrainRecording:
    try:
        import numpy as np
    except ImportError as e:  # pragma: no cover
        raise ValidationError("Reading acquisition formats requires NumPy.") from e
    try:
        import neo.io
    except ImportError as e:
        from obrian.core.release import install_hint

        raise ValidationError(
            f"Reading Blackrock/Neuralynx/Plexon files requires python-neo. {install_hint('neo')}"
        ) from e

    ext = path.suffix.lower()
    class_name, label = _NEO_READERS[ext]
    io_cls = getattr(neo.io, class_name)
    # NeuralynxIO reads a directory of per-channel .ncs files — passing one
    # file means the whole dataset directory.
    target = str(path.parent) if class_name == "NeuralynxIO" else str(path)
    try:
        reader = io_cls(filename=target)
        block = reader.read_block(lazy=False)
    except Exception as e:
        raise ValidationError(f"Cannot read {path.name} as {label} data: {e}") from e

    segments = list(block.segments)
    if not segments:
        raise ValidationError(f"{path.name} contains no data segments.")
    if len(segments) > 1:
        raise ValidationError(
            f"{path.name} has {len(segments)} recording segments. Ingestion "
            "never concatenates segments — export the segment you want first."
        )
    signals = list(segments[0].analogsignals)
    if not signals:
        raise ValidationError(f"{path.name} contains no continuous signals.")

    # Multiple analog signals are separate streams (e.g. different filter
    # bands) — never merge; require exactly one.
    if len(signals) > 1:
        desc = [str(getattr(s, "name", "?")) for s in signals]
        raise ValidationError(
            f"{path.name} carries {len(signals)} separate analog signals: {desc}. "
            "Ingestion never merges streams — export the one you want first."
        )
    sig = signals[0]

    native_unit = str(sig.units.dimensionality)
    try:
        arr = np.asarray(sig.rescale("V"), dtype=float)  # (samples, channels)
        units = "V"
    except Exception:
        # non-electrical units (rare) — keep native, honestly labelled
        arr = np.asarray(sig.magnitude if hasattr(sig, "magnitude") else sig, dtype=float)
        units = str(sig.units)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] < 2:
        raise ValidationError(f"{path.name} has no samples.")
    arr = np.ascontiguousarray(arr.T)  # (channels, samples)
    n_ch = arr.shape[0]

    sampling_rate = None
    if getattr(sig, "sampling_rate", None) is not None:
        sampling_rate = float(sig.sampling_rate.rescale("Hz"))
    ch_names = _channel_names(sig, n_ch)

    metadata: dict = {
        "acquisition_system": label,
        "n_times": int(arr.shape[1]),
        "neo_native_unit": native_unit,
        "neo_signal_name": str(getattr(sig, "name", "") or ""),
    }
    if units != "V":
        metadata["neo_units_unconverted"] = units

    return BrainRecording(
        data=arr,
        modality=modality or "ieeg",
        sampling_rate=sampling_rate,
        channel_names=ch_names,
        channel_units=[units] * n_ch,
        units=units,
        source_path=path,
        source_format=ext.lstrip("."),
        metadata=metadata,
    )


def _channel_names(sig, n_ch: int) -> list[str]:
    try:
        arr = getattr(sig, "array_annotations", None) or {}
        names = arr.get("channel_names")
        if names is not None and len(names) == n_ch:
            return [str(n) for n in names]
    except Exception:
        pass
    return [f"ch{i}" for i in range(n_ch)]
