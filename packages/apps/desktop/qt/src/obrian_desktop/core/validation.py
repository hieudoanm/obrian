"""Central recording validation — coded, structured findings.

Wraps the inspection metadata dict (``core.inspect``) and, when a
``BrainRecording`` is available, the SDK's ``findings()`` into one
deterministic report. Every finding carries a stable ``code``, a
severity (``error``/``warning``/``info``), the affected ``field``, a
human-readable ``message``, a corrective ``action`` and the operations
or model use it ``blocks``.

Severity semantics:

- ``error`` — the recording is invalid or the field is inconsistent;
  dependent operations cannot run.
- ``warning`` — valid recording, incomplete metadata; some operations
  degrade or refuse.
- ``info`` — context only; nothing is blocked.

Missing *optional* metadata never produces an ``error``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Severity = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class Finding:
    """One validation observation."""

    code: str
    severity: Severity
    field: str
    message: str
    action: str | None = None
    blocks: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "field": self.field,
            "message": self.message,
            "action": self.action,
            "blocks": list(self.blocks),
        }


@dataclass
class ValidationReport:
    """Ordered findings plus derived verdicts."""

    findings: list[Finding] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def infos(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "info"]

    @property
    def valid(self) -> bool:
        """True when no error-severity finding exists."""
        return not self.errors

    def blocks_op(self, op_key: str) -> list[Finding]:
        """Findings that prevent ``op_key`` from running correctly."""
        return [f for f in self.findings if op_key in f.blocks]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "n_info": len(self.infos),
            "findings": [f.to_dict() for f in self.findings],
        }


# -- finding codes ---------------------------------------------------------------

MISSING_FILE = "missing-file"
UNREADABLE = "unreadable"
BAD_SHAPE = "bad-shape"
NO_CHANNELS = "no-channels"
DUP_CHANNEL_NAMES = "dup-channel-names"
MISSING_SFREQ = "missing-sfreq"
BAD_SFREQ = "bad-sfreq"
MISSING_MODALITY = "missing-modality"
UNKNOWN_MODALITY = "unknown-modality"
MISSING_CHANNEL_TYPES = "missing-channel-types"
MISSING_UNITS = "missing-units"
MISSING_POSITIONS = "missing-positions"
INCONSISTENT_CHANNEL_META = "inconsistent-channel-meta"
BAD_CHANNELS_FLAGGED = "bad-channels-flagged"
MULTI_ARRAY_NPZ = "multi-array-npz"
NAN_INF_DATA = "nan-inf-data"
UNSUPPORTED_OP_MODALITY = "unsupported-op-modality"
VOLUME_NO_TIMESERIES = "volume-no-timeseries"


def validate_inspect(meta: dict[str, Any]) -> ValidationReport:
    """Build a report from an ``inspect_file`` metadata dict.

    ``meta`` is the dict produced by ``core.inspect`` (``ok``, ``error``,
    ``modality``, ``sfreq``, ``n_channels``, ``n_samples``, ``shape``,
    ``channel_names``, ``channel_types``, ``channel_units``,
    ``bad_channels``, ``has_positions``, ``arrays``, ``format`` …).
    """
    out: list[Finding] = []

    def add(
        code: str,
        sev: Severity,
        field_name: str,
        msg: str,
        action: str | None = None,
        blocks: tuple[str, ...] = (),
    ) -> None:
        out.append(Finding(code, sev, field_name, msg, action, blocks))

    if not meta.get("ok"):
        err = str(meta.get("error") or "inspection failed")
        add(UNREADABLE, "error", "file", err, "check the file is readable and supported")
        return ValidationReport(out)

    modality = (meta.get("modality") or "").lower()
    if not modality or modality == "unknown":
        add(
            MISSING_MODALITY,
            "warning",
            "modality",
            "Modality is unknown — model compatibility cannot be verified.",
            'set "modality" in the .json sidecar or re-import with a modality',
            blocks=("model_inference",),
        )
    elif modality not in {"eeg", "meg", "ieeg", "fnirs", "fmri"}:
        add(
            UNKNOWN_MODALITY,
            "warning",
            "modality",
            f"Modality '{modality}' is outside the registry set.",
            None,
            blocks=("model_inference",),
        )

    sfreq = meta.get("sfreq")
    if sfreq is None:
        add(
            MISSING_SFREQ,
            "warning",
            "sampling_rate",
            "Sampling rate is unknown; duration, resampling and model "
            "compatibility are unreliable.",
            'add "sampling_rate" (Hz) to the sidecar or use an MNE format',
            blocks=("resample", "model_inference"),
        )
    elif not isinstance(sfreq, (int, float)) or sfreq <= 0:
        add(
            BAD_SFREQ,
            "error",
            "sampling_rate",
            f"Invalid sampling rate {sfreq}.",
            "use a positive finite number (Hz)",
            blocks=("resample", "crop", "model_inference"),
        )

    n_ch = meta.get("n_channels")
    names = list(meta.get("channel_names") or [])
    if n_ch in (None, 0):
        add(
            NO_CHANNELS,
            "warning",
            "channels",
            "Channel count cannot be determined.",
            "provide channel_names or a channel×time array",
        )
    if names and len(set(names)) != len(names):
        add(
            DUP_CHANNEL_NAMES,
            "warning",
            "channel_names",
            "Channel names contain duplicates.",
            "rename channels before channel-selecting",
            blocks=("select_channels",),
        )

    types = list(meta.get("channel_types") or [])
    units = list(meta.get("channel_units") or [])
    if n_ch and not types:
        add(
            MISSING_CHANNEL_TYPES,
            "info",
            "channel_types",
            "Channel types are unknown; type-aware ops (e.g. average "
            "reference pools, model channel mapping) fall back to names.",
            'use an MNE format or add "channel_types" to the sidecar',
        )
    if n_ch and not units:
        add(
            MISSING_UNITS,
            "info",
            "units",
            "Physical units are unknown; amplitudes may be misinterpreted.",
            'add "units" or "channel_units" to the sidecar',
        )
    for field_name, values in (("channel_types", types), ("channel_units", units)):
        if values and n_ch and len(values) != n_ch:
            add(
                INCONSISTENT_CHANNEL_META,
                "error",
                field_name,
                f"{field_name} has {len(values)} entries but the recording has {n_ch} channels.",
                "align the list with channel_names",
            )

    if meta.get("bad_channels"):
        add(
            BAD_CHANNELS_FLAGGED,
            "info",
            "bad_channels",
            f"{len(meta['bad_channels'])} channel(s) flagged bad — they stay "
            "in the data unless removed by channel selection.",
            None,
        )
    if meta.get("has_positions") is False and modality in {"eeg", "ieeg", "meg"}:
        add(
            MISSING_POSITIONS,
            "info",
            "channel_positions",
            "No electrode/sensor positions — spatial views and position-aware ops are unavailable.",
            "use a format carrying positions (FIF, BIDS electrodes.tsv)",
        )

    arrays = meta.get("arrays") or {}
    if len(arrays) > 1:
        add(
            MULTI_ARRAY_NPZ,
            "warning",
            "array",
            f"Archive contains {len(arrays)} arrays — an explicit "
            '"array" sidecar key is required to pick the signal.',
            'add "array": "<name>" to the .json sidecar',
            blocks=("preprocess", "model_inference"),
        )

    shape = meta.get("shape") or []
    if shape and len(shape) >= 2 and modality == "fmri" and len(shape) < 4:
        add(
            VOLUME_NO_TIMESERIES,
            "info",
            "shape",
            "Volume has no time axis — it is a single 3-D image.",
            None,
        )
    return ValidationReport(out)


def validate_recording(rec: Any) -> ValidationReport:
    """Validate a live ``BrainRecording`` via the SDK's ``findings()``.

    SDK findings are mapped onto coded desktop findings; codes are
    derived from the SDK ``field`` so reports stay comparable.
    """
    out: list[Finding] = []
    try:
        raw = rec.findings()
    except Exception:
        raw = []
    for f in raw:
        sev = getattr(f, "severity", "warning")
        field_name = getattr(f, "field", "")
        code = {
            "data": UNREADABLE,
            "modality": UNKNOWN_MODALITY,
            "sampling_rate": BAD_SFREQ if sev == "error" else MISSING_SFREQ,
            "channels": NO_CHANNELS,
            "channel_names": DUP_CHANNEL_NAMES,
        }.get(field_name, "sdk-finding")
        out.append(
            Finding(
                code,
                sev if sev in ("error", "warning") else "warning",
                field_name,
                str(getattr(f, "message", "")),
                getattr(f, "action", None),
            )
        )
    return ValidationReport(out)


def findings_for_qml(report: ValidationReport) -> list[dict[str, str]]:
    """QML-shaped ``{text, kind}`` rows — errors first, then warnings."""
    kind = {"error": "error", "warning": "warning", "info": "neutral"}
    rows = [
        {"text": f.message, "kind": kind[f.severity], "code": f.code, "field": f.field}
        for f in report.errors + report.warnings + report.infos
    ]
    if report.valid and not report.warnings:
        rows.insert(0, {"text": "Recording validated — no issues found", "kind": "success"})
    return rows
