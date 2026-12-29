"""Preprocessing op registry — specs, labels, modality compatibility.

Each op declares ``kind`` (``recording`` = BrainRecording method,
``array`` = ndarray transform in ``signal_ops``), ``modalities`` it applies
to, and a ``params`` schema the QML editor renders. ``pipeline_issues``
validates a pipeline against a recording's modality before execution.
"""

from __future__ import annotations

from typing import Any

SIGNAL_MODALITIES = {"eeg", "meg", "ieeg", "fnirs", "eog", "emg", "eeg_ecog", "seeg"}
_ALL_SIGNAL = sorted(SIGNAL_MODALITIES)

_NUM = {"kind": "number"}
_TXT = {"kind": "text"}
_CHOICE = {"kind": "choice"}


#: Metadata transformation contract attached to every op. ``changes``
#: lists metadata fields the op alters; ``records`` notes what lands in
#: ``recording.metadata`` / the derivative sidecar. Ops not listed keep
#: all other metadata unchanged.
META_CONTRACTS: dict[str, dict[str, Any]] = {
    "crop": {"changes": ["n_times", "duration_s"], "records": "op params in metadata.operations"},
    "resample": {
        "changes": ["sampling_rate", "n_times", "duration_s"],
        "records": "new sampling_rate + method in metadata.operations",
    },
    "select_channels": {
        "changes": ["n_channels", "channel_names", "channel_types", "channel_units"],
        "invalidates": ["bad_channels entries for removed channels"],
        "records": "selected channel list in metadata.operations",
    },
    "bandpass": {"changes": ["signal_values"], "records": "filter params in metadata.operations"},
    "highpass": {"changes": ["signal_values"], "records": "filter params in metadata.operations"},
    "lowpass": {"changes": ["signal_values"], "records": "filter params in metadata.operations"},
    "notch": {"changes": ["signal_values"], "records": "filter params in metadata.operations"},
    "average_reference": {
        "changes": ["signal_values", "reference"],
        "records": "reference method, pool channels and exclusions",
    },
    "mark_bad_channels": {
        "changes": ["bad_channels"],
        "records": "marked names in metadata.bad_channels (channels stay in data)",
    },
}


def _spec(label: str, params: list[dict], modalities: list[str], kind: str) -> dict[str, Any]:
    return {"label": label, "params": params, "modalities": modalities, "kind": kind}


OPS: dict[str, dict[str, Any]] = {
    "crop": _spec(
        "Crop (time)",
        [
            {"key": "start_s", "label": "Start (s)", **_NUM, "default": 0.0},
            {"key": "stop_s", "label": "Stop (s, blank = end)", **_TXT, "default": ""},
        ],
        _ALL_SIGNAL,
        "recording",
    ),
    "resample": _spec(
        "Resample",
        [
            {"key": "to_hz", "label": "Target Hz", **_NUM, "default": 128.0},
            {
                "key": "method",
                "label": "Method",
                **_CHOICE,
                "choices": ["fft", "polyphase"],
                "default": "fft",
            },
        ],
        _ALL_SIGNAL,
        "recording",
    ),
    "select_channels": _spec(
        "Select channels",
        [
            {
                "key": "names",
                "label": "Names (comma-sep, blank = keep all)",
                **_TXT,
                "default": "",
            },
        ],
        _ALL_SIGNAL,
        "recording",
    ),
    "bandpass": _spec(
        "Band-pass filter",
        [
            {"key": "low_hz", "label": "Low cut-off (Hz)", **_NUM, "default": 1.0},
            {"key": "high_hz", "label": "High cut-off (Hz)", **_NUM, "default": 40.0},
        ],
        _ALL_SIGNAL,
        "array",
    ),
    "highpass": _spec(
        "High-pass filter",
        [{"key": "freq_hz", "label": "Cut-off (Hz)", **_NUM, "default": 0.1}],
        _ALL_SIGNAL,
        "array",
    ),
    "lowpass": _spec(
        "Low-pass filter",
        [{"key": "freq_hz", "label": "Cut-off (Hz)", **_NUM, "default": 40.0}],
        _ALL_SIGNAL,
        "array",
    ),
    "notch": _spec(
        "Notch filter",
        [
            {"key": "freq_hz", "label": "Centre (Hz)", **_NUM, "default": 50.0},
            {"key": "bandwidth_hz", "label": "Bandwidth (Hz)", **_NUM, "default": 2.0},
        ],
        _ALL_SIGNAL,
        "array",
    ),
    "average_reference": _spec(
        "Average reference",
        [
            {
                "key": "ref_channels",
                "label": "Reference channels (comma-sep, blank = eligible EEG)",
                **_TXT,
                "default": "",
            },
            {
                "key": "exclude_bad",
                "label": "Exclude marked-bad channels",
                **_CHOICE,
                "choices": ["yes", "no"],
                "default": "yes",
            },
        ],
        ["eeg", "ieeg", "eeg_ecog", "seeg"],
        "array",
    ),
    "mark_bad_channels": _spec(
        "Mark bad channels",
        [
            {
                "key": "names",
                "label": "Names (comma-sep)",
                **_TXT,
                "default": "",
            },
        ],
        _ALL_SIGNAL,
        "array",
    ),
}


def op_label(op: dict[str, Any]) -> str:
    """Human-readable one-liner for an op instance."""
    key, p = op["key"], op.get("params", {})
    if key == "crop":
        stop = p.get("stop_s")
        return f"Crop {p.get('start_s', 0)}s → {stop if stop not in (None, '') else 'end'}"
    if key == "resample":
        return f"Resample → {p.get('to_hz')} Hz ({p.get('method', 'fft')})"
    if key == "select_channels":
        names = [n.strip() for n in str(p.get("names", "")).split(",") if n.strip()]
        if not names:
            return "Select channels (all)"
        plural = "s" if len(names) != 1 else ""
        return f"Select {len(names)} channel{plural}"
    if key == "bandpass":
        return f"Band-pass {p.get('low_hz', '?')}-{p.get('high_hz', '?')} Hz"
    if key in ("highpass", "lowpass"):
        return f"{key.replace('_', '-')} {p.get('freq_hz', '?')} Hz"
    if key == "notch":
        return f"Notch {p.get('freq_hz', '?')} Hz ±{p.get('bandwidth_hz', '?') / 2} Hz"
    if key == "average_reference":
        explicit = str(p.get("ref_channels", "")).strip()
        if explicit:
            n = len([x for x in explicit.split(",") if x.strip()])
            return f"Average reference ({n} explicit channel{'s' if n != 1 else ''})"
        return "Average reference (eligible channels)"
    if key == "mark_bad_channels":
        names = [n.strip() for n in str(p.get("names", "")).split(",") if n.strip()]
        return f"Mark {len(names)} bad channel{'s' if len(names) != 1 else ''}"
    return key


def op_contract(key: str) -> dict[str, Any]:
    """Metadata transformation contract for ``key`` (empty when unknown)."""
    return META_CONTRACTS.get(key, {})


def pipeline_issues(modality: str, ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compatibility report for ``ops`` against a recording ``modality``.

    Returns ``[{index, key, level, message}]`` — ``level`` is ``error``
    (op cannot apply) or ``warning`` (modality unknown / marginal fit).
    Disabled steps are skipped.
    """
    out: list[dict[str, Any]] = []
    mod = (modality or "").lower()
    for i, op in enumerate(ops):
        if op.get("enabled") is False:
            continue
        spec = OPS.get(op.get("key", ""))
        if spec is None:
            out.append(
                {
                    "index": i,
                    "key": op.get("key", "?"),
                    "level": "error",
                    "message": f"Unknown op '{op.get('key')}'",
                }
            )
            continue
        allowed = spec.get("modalities") or []
        if mod and mod not in allowed:
            out.append(
                {
                    "index": i,
                    "key": op["key"],
                    "level": "error",
                    "message": f"'{spec['label']}' does not apply to {mod} recordings",
                }
            )
        elif not mod:
            out.append(
                {
                    "index": i,
                    "key": op["key"],
                    "level": "warning",
                    "message": f"Modality unknown — '{spec['label']}' applicability unverified",
                }
            )
    return out
