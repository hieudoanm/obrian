"""Recording inspection — metadata reads, windowed data access, events.

Everything here is *lazy*: inspecting a file never materialises its signal
data, and windowed reads return at most a bounded, decimated slice. The
format coverage intentionally mirrors ``obrian.data.formats`` — the SDK stays
the authority on what can be loaded; this module only answers "what is this
file?" and "give me this slice" cheaply enough for interactive use.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

#: Suffixes the OBrian SDK can load (obrian.data.formats._FORMATS).
SUPPORTED_SUFFIXES = {
    ".npy",
    ".npz",
    ".fif",
    ".edf",
    ".bdf",
    ".vhdr",
    ".snirf",
    ".nir",
    ".hdr",
}

_MNE_SUFFIXES = SUPPORTED_SUFFIXES - {".npy", ".npz"}

#: Neuroimaging formats we recognise but cannot ingest — same list the SDK
#: rejects in ``load_recording``; mirrored so the UI can explain *why*.
_UNSUPPORTED_NEUROIMAGING = {
    ".dtseries.nii": "CIFTI dense time series",
    ".dscalar.nii": "CIFTI dense scalar",
    ".nii.gz": "NIfTI volume",
    ".nii": "NIfTI volume",
    ".gii": "GIFTI surface",
    ".mgz": "FreeSurfer volume",
}

# Mirrors obrian.data.formats._CHANNEL_UNIT / _FNMIRS_TYPES / _guess_modality.
_FNMIRS_TYPES = {"fnirs_cw_amplitude", "fnirs_od", "hbo", "hbr"}
_CHANNEL_UNIT = {
    "eeg": "V",
    "seeg": "V",
    "ecog": "V",
    "dbs": "V",
    "mag": "T",
    "grad": "T/m",
    "planar1": "T/m",
    "planar2": "T/m",
    "hbo": "M",
    "hbr": "M",
    "fnirs_od": "OD",
    "fnirs_cw_amplitude": "V",
}


def _guess_modality(ch_types: list[str]) -> str:
    if any(t in _FNMIRS_TYPES for t in ch_types):
        return "fnirs"
    if any(t in ("seeg", "ecog", "dbs") for t in ch_types):
        return "ieeg"
    if any(t in ("mag", "grad", "planar1", "planar2") for t in ch_types):
        return "meg"
    return "eeg"


def _empty(path: Path, **kw: Any) -> dict[str, Any]:
    out = {
        "ok": False,
        "error": None,
        "path": str(path),
        "file_size": None,
        "format": path.suffix.lstrip(".").lower() or "file",
        "modality": "unknown",
        "sfreq": None,
        "n_channels": None,
        "n_samples": None,
        "duration_s": None,
        "units": None,
        "channel_names": [],
        "channel_types": [],
        "channel_units": [],
        "bad_channels": [],
        "has_positions": False,
        "channel_positions": [],
        "n_events": 0,
        "subject": None,
        "session": None,
        "task": None,
        "shape": None,
        "dtype": None,
    }
    out.update(kw)
    try:
        out["file_size"] = path.stat().st_size
    except OSError:
        pass
    return out


def _unsupported_reason(path: Path) -> str | None:
    name = path.name.lower()
    for ext, kind in _UNSUPPORTED_NEUROIMAGING.items():
        if name.endswith(ext):
            return (
                f"{kind} input is not supported yet. fMRI models currently "
                "accept parcellated time series as .npy/.npz; CIFTI/NIfTI "
                "ingestion is not implemented in OBrian."
            )
    return None


def _sidecar(path: Path) -> dict[str, Any]:
    """Read the ``<file>.json`` sidecar OBrian uses for NumPy recordings.

    Also picks up optional descriptive keys (subject/session/task/events)
    that the SDK ignores but the Explorer can display.
    """
    sidecar = path.with_suffix(path.suffix + ".json")
    if not sidecar.is_file():
        return {}
    try:
        meta = json.loads(sidecar.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    return meta if isinstance(meta, dict) else {}


def inspect_file(path: str | Path) -> dict[str, Any]:
    """Metadata-only inspection. Never reads signal data into memory."""
    p = Path(path).expanduser()
    reason = _unsupported_reason(p)
    if reason:
        return _empty(p, error=reason)
    if not p.is_file():
        return _empty(p, error=f"File not found: {p}")
    suffix = p.suffix.lower()
    if suffix in (".npy", ".npz"):
        return _inspect_numpy(p)
    if suffix in _MNE_SUFFIXES:
        return _inspect_mne(p)
    supported = ", ".join(sorted(s.lstrip(".") for s in SUPPORTED_SUFFIXES))
    return _empty(
        p,
        error=(
            f"Unsupported format '{p.suffix or '(none)'}'. "
            f"Supported: {supported}. Neuroimaging volumes (.nii, .nii.gz, "
            ".gii, .mgz, CIFTI) are recognised but not yet ingestible."
        ),
    )


def _inspect_numpy(path: Path) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError:
        return _empty(path, error="Reading .npy files requires NumPy.")
    try:
        if path.suffix.lower() == ".npz":
            z = np.load(path)
            if not z.files:
                return _empty(path, error=f"{path.name} contains no arrays.")
            arr = z[z.files[0]]
        else:
            arr = np.load(path, mmap_mode="r")
    except Exception as e:
        return _empty(path, error=f"Cannot read NumPy recording: {e}")
    if arr.ndim not in (2, 3, 4):
        return _empty(path, error=f"NumPy recording must be 2-D, 3-D or 4-D, got {arr.ndim}-D.")
    shape = [int(s) for s in arr.shape]
    n_ch = shape[-2] if arr.ndim >= 2 else shape[0]
    n_samples = shape[-1]
    meta = _sidecar(path)
    names = list(meta.get("channel_names") or [])
    types = list(meta.get("channel_types") or [])
    units = list(meta.get("channel_units") or [])
    positions = meta.get("channel_positions") or []
    xyz = [
        [float(p[0]), float(p[1]), float(p[2])]
        for p in positions
        if isinstance(p, (list, tuple)) and len(p) >= 3
    ]
    events = meta.get("events") or meta.get("annotations") or []
    sfreq = meta.get("sampling_rate")
    duration = (n_samples / sfreq) if isinstance(sfreq, (int, float)) and sfreq > 0 else None
    modality = meta.get("modality") or "unknown"
    return _empty(
        path,
        ok=True,
        modality=modality if isinstance(modality, str) else "unknown",
        sfreq=float(sfreq) if isinstance(sfreq, (int, float)) else None,
        n_channels=n_ch,
        n_samples=n_samples,
        duration_s=duration,
        units=meta.get("units") if isinstance(meta.get("units"), str) else None,
        channel_names=names[:n_ch],
        channel_types=types[:n_ch],
        channel_units=units[:n_ch],
        has_positions=bool(positions),
        channel_positions=xyz[:n_ch],
        bad_channels=[str(b) for b in (meta.get("bad_channels") or [])],
        n_events=len(events) if isinstance(events, list) else 0,
        subject=_str_or_none(meta.get("subject")),
        session=_str_or_none(meta.get("session")),
        task=_str_or_none(meta.get("task")),
        shape=shape,
        dtype=str(arr.dtype),
    )


def _inspect_mne(path: Path) -> dict[str, Any]:
    try:
        import mne
        import numpy as np
    except ImportError:
        return _empty(
            path,
            error="Reading this format requires MNE-Python (install the 'models' extra).",
        )
    try:
        raw = mne.io.read_raw(path, preload=False, verbose="ERROR")
    except Exception as e:
        return _empty(path, error=f"Cannot read recording: {type(e).__name__}: {e}")
    try:
        picks = mne.pick_types(raw.info, meg=True, eeg=True, fnirs=True, seeg=True, ecog=True)
        ch_names = [raw.ch_names[i] for i in picks]
        ch_types = [raw.get_channel_types(picks=[i])[0] for i in picks]
        ch_units = [_CHANNEL_UNIT.get(t, "unknown") for t in ch_types]
        bads = list(raw.info["bads"] or [])
        has_pos = False
        ch_pos: list[list[float]] = []
        for i in picks:
            loc = raw.info["chs"][i].get("loc")
            try:
                xyz = [float(loc[0]), float(loc[1]), float(loc[2])]
            except (TypeError, ValueError, IndexError):
                xyz = [0.0, 0.0, 0.0]
            if loc is not None and np.abs(np.asarray(loc[:3], dtype=float)).sum() > 0:
                has_pos = True
            ch_pos.append(xyz)
        n_times = int(raw.n_times)
        sfreq = float(raw.info["sfreq"])
        duration = float(raw.times[-1]) if n_times else 0.0
        n_events = len(raw.annotations) if raw.annotations is not None else 0
        subj = raw.info.get("subject_info") or {}
        subject = subj.get("his_id") if isinstance(subj, dict) else None
        known = {u for u in ch_units if u != "unknown"}
        units = known.pop() if len(known) == 1 else None
        return _empty(
            path,
            ok=True,
            modality=_guess_modality(ch_types),
            sfreq=sfreq,
            n_channels=len(ch_names),
            n_samples=n_times,
            duration_s=duration,
            units=units,
            channel_names=ch_names,
            channel_types=ch_types,
            channel_units=ch_units,
            bad_channels=[b for b in bads if b in ch_names],
            has_positions=has_pos,
            channel_positions=ch_pos,
            n_events=n_events,
            subject=_str_or_none(subject),
            shape=[len(ch_names), n_times],
            dtype=None,
        )
    finally:
        raw.close()


def _str_or_none(v: Any) -> str | None:
    return str(v) if v is not None and str(v) else None


# -- windowed reads -----------------------------------------------------------


def read_window(
    path: str | Path,
    *,
    modality: str | None = None,
    start_s: float = 0.0,
    stop_s: float | None = None,
    channel_names: list[str] | None = None,
    max_points: int = 4000,
) -> dict[str, Any]:
    """Read a bounded time window for the signal viewer.

    Returns ``{names, sfreq, t0, t1, rows, cols, data}`` where ``data`` is a
    flat row-major float32 list (``rows`` channels × ``cols`` samples,
    column-decimated to ``max_points`` when needed). The returned ``sfreq`` is
    the *effective* rate after decimation and ``t0``/``t1`` the covered
    interval in seconds. Raises ``ValueError`` with a user-readable message
    for unsupported payloads (volumes, unknown rates).
    """
    p = Path(path).expanduser()
    suffix = p.suffix.lower()
    if suffix in (".npy", ".npz"):
        return _numpy_window(p, start_s, stop_s, channel_names, max_points)
    if suffix in _MNE_SUFFIXES:
        return _mne_window(p, start_s, stop_s, channel_names, max_points)
    raise ValueError(f"Cannot read signal data from '{p.suffix}' files.")


def _window_bounds(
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


def _finish_window(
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


def _numpy_window(
    path: Path,
    start_s: float,
    stop_s: float | None,
    channel_names: list[str] | None,
    max_points: int,
) -> dict[str, Any]:
    import numpy as np

    if path.suffix.lower() == ".npz":
        z = np.load(path)
        arr = z[z.files[0]]
    else:
        arr = np.load(path, mmap_mode="r")
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(
            f"This recording is {arr.ndim}-D (e.g. a volumetric fMRI array) — "
            "there is no channel×time signal to display."
        )
    meta = _sidecar(path)
    all_names = list(meta.get("channel_names") or [])
    sfreq = meta.get("sampling_rate")
    if not isinstance(sfreq, (int, float)) or sfreq <= 0:
        raise ValueError(
            "Sampling rate is unknown — windowed reading needs it. "
            "Add a 'sampling_rate' key to the .json sidecar or use an MNE format."
        )
    sfreq = float(sfreq)
    n_times = arr.shape[1]
    i0, i1, step = _window_bounds(n_times, sfreq, start_s, stop_s, max_points)
    # Strided column slice first (a view), then fancy channel indexing copies
    # only the decimated window — never the whole file.
    window = arr[:, i0:i1:step]
    idx = _channel_index(arr.shape[0], all_names, channel_names)
    sel = np.asarray(window[idx], dtype=np.float32)
    out_names = [all_names[i] if i < len(all_names) else f"ch{i}" for i in idx]
    return _finish_window(sel, out_names, sfreq, i0 / sfreq, step)


def _mne_window(
    path: Path,
    start_s: float,
    stop_s: float | None,
    channel_names: list[str] | None,
    max_points: int,
) -> dict[str, Any]:
    import mne
    import numpy as np

    raw = mne.io.read_raw(path, preload=False, verbose="ERROR")
    try:
        sfreq = float(raw.info["sfreq"])
        duration = float(raw.times[-1]) if raw.n_times else 0.0
        t0c = max(0.0, min(start_s, duration))
        t1c = duration if stop_s is None else max(t0c, min(stop_s, duration))
        if t1c <= t0c:
            raise ValueError(
                f"Requested window [{start_s}, {stop_s}) s is outside the "
                f"recording (duration {duration:.2f} s)."
            )
        raw.crop(t0c, t1c)
        picks = mne.pick_types(raw.info, meg=True, eeg=True, fnirs=True, seeg=True, ecog=True)
        picked_names = [raw.ch_names[i] for i in picks]
        if channel_names:
            wanted = [n for n in channel_names if n in picked_names]
            idx = [picked_names.index(n) for n in wanted]
        else:
            idx = list(range(len(picked_names)))
        if not idx:
            raise ValueError("None of the selected channels exist in this recording.")
        names = [picked_names[i] for i in idx]
        # Read the crop, then decimate columns in memory (the crop is already
        # bounded by the requested window).
        data = raw.get_data(picks=[int(picks[i]) for i in idx])
        n_times = data.shape[1]
        step = max(1, int(np.ceil(n_times / max(1, max_points))))
        data = data[:, ::step]
        return _finish_window(data, names, sfreq, t0c, step)
    finally:
        raw.close()


def _channel_index(n_channels: int, all_names: list[str], wanted: list[str] | None):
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


def extract_window(
    path: str | Path,
    *,
    start_s: float = 0.0,
    stop_s: float | None = None,
    channel_names: list[str] | None = None,
) -> dict[str, Any]:
    """Full-fidelity (non-decimated) channel×time slice for derived exports.

    Returns ``{data, names, sfreq, t0, t1, units}`` where ``data`` is a
    float32 ``(channels, times)`` ndarray covering ``[start_s, stop_s)``.
    Unlike :func:`read_window` nothing is downsampled — callers must bound
    the window themselves. Raises ``ValueError`` for unsupported payloads.
    """
    import numpy as np

    p = Path(path).expanduser()
    suffix = p.suffix.lower()
    if suffix in (".npy", ".npz"):
        if suffix == ".npz":
            z = np.load(p)
            arr = z[z.files[0]]
        else:
            arr = np.load(p, mmap_mode="r")
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(
                f"This recording is {arr.ndim}-D — only channel×time arrays "
                "can be exported as derived recordings."
            )
        meta = _sidecar(p)
        all_names = list(meta.get("channel_names") or [])
        sfreq = meta.get("sampling_rate")
        if not isinstance(sfreq, (int, float)) or sfreq <= 0:
            raise ValueError("Sampling rate is unknown; cannot define a time window.")
        sfreq = float(sfreq)
        # Full fidelity — no column decimation (max_points >> any real span).
        i0, i1, _ = _window_bounds(arr.shape[1], sfreq, start_s, stop_s, 1 << 40)
        idx = _channel_index(arr.shape[0], all_names, channel_names)
        data = np.asarray(arr[idx, i0:i1], dtype=np.float32)
        names = [all_names[i] if i < len(all_names) else f"ch{i}" for i in idx]
        units = meta.get("units") if isinstance(meta.get("units"), str) else None
        return {
            "data": data,
            "names": names,
            "sfreq": sfreq,
            "t0": i0 / sfreq,
            "t1": i1 / sfreq,
            "units": units,
        }
    if suffix in _MNE_SUFFIXES:
        raw = _mne_raw(p)
        try:
            sfreq = float(raw.info["sfreq"])
            duration = float(raw.times[-1]) if raw.n_times else 0.0
            t0 = max(0.0, min(start_s, duration))
            t1 = duration if stop_s is None else max(t0, min(stop_s, duration))
            if t1 <= t0:
                raise ValueError(
                    f"Requested window [{start_s}, {stop_s}) s is outside the "
                    f"recording (duration {duration:.2f} s)."
                )
            raw.crop(t0, t1)
            picks = _mne_signal_picks(raw, channel_names)
            names = [raw.ch_names[i] for i in picks]
            data = raw.get_data(picks=picks).astype(np.float32)
            units = {
                u
                for u in (_CHANNEL_UNIT.get(raw.get_channel_types(picks=[i])[0], "") for i in picks)
            }
            return {
                "data": data,
                "names": names,
                "sfreq": sfreq,
                "t0": t0,
                "t1": t1,
                "units": units.pop() if len(units) == 1 else None,
            }
        finally:
            raw.close()
    raise ValueError(f"Cannot export '{p.suffix}' recordings as derived data.")


def _mne_raw(path: Path):
    import mne

    return mne.io.read_raw(path, preload=False, verbose="ERROR")


def _mne_signal_picks(raw, channel_names: list[str] | None):
    """Channel indices (into raw.ch_names) for the picked signal channels."""
    import mne

    picks = mne.pick_types(raw.info, meg=True, eeg=True, fnirs=True, seeg=True, ecog=True)
    if not channel_names:
        return [int(i) for i in picks]
    pos = {raw.ch_names[i]: i for i in picks}
    idx = [pos[n] for n in channel_names if n in pos]
    if not idx:
        raise ValueError("None of the selected channels exist in this recording.")
    return idx


# -- events / annotations -----------------------------------------------------


def file_events(path: str | Path) -> list[dict[str, Any]]:
    """Events/annotations stored *inside* the recording file.

    MNE formats expose ``raw.annotations``; NumPy recordings may carry an
    ``events``/``annotations`` list in their ``.json`` sidecar. Returns
    ``[{onset_s, duration_s, description, kind}]`` sorted by onset.
    """
    p = Path(path).expanduser()
    suffix = p.suffix.lower()
    if suffix in (".npy", ".npz"):
        meta = _sidecar(p)
        raw = meta.get("events") or meta.get("annotations") or []
        out = []
        for e in raw if isinstance(raw, list) else []:
            if not isinstance(e, dict):
                continue
            out.append(
                {
                    "onset_s": _float_or(e.get("onset_s", e.get("onset", 0.0))),
                    "duration_s": _float_or(e.get("duration_s", e.get("duration", 0.0))),
                    "description": str(e.get("description", e.get("text", ""))),
                    "kind": str(e.get("kind", "file")),
                }
            )
        return sorted(out, key=lambda e: e["onset_s"])
    if suffix in _MNE_SUFFIXES:
        try:
            import mne
        except ImportError:
            return []
        try:
            raw = mne.io.read_raw(p, preload=False, verbose="ERROR")
        except Exception:
            return []
        try:
            anns = raw.annotations
            if anns is None:
                return []
            out = []
            for a in anns:
                out.append(
                    {
                        "onset_s": float(a["onset"]),
                        "duration_s": float(a.get("duration", 0.0) or 0.0),
                        "description": str(a.get("description", "")),
                        "kind": str(a.get("kind", "file")),
                    }
                )
            return sorted(out, key=lambda e: e["onset_s"])
        finally:
            raw.close()
    return []


def _float_or(v: Any) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else 0.0
    except (TypeError, ValueError):
        return 0.0


# -- spatial ------------------------------------------------------------------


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
