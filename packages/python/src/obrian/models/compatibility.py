"""Model/recording compatibility inspection.

``inspect_compatibility`` compares a manifest's *declared* input contract
(``input``, ``modalities``, ``verification``) against a recording's known
metadata. It is deliberately conservative:

- a modality the adapter does not implement is ``incompatible``;
- a declared-but-different sampling rate, channel count, units or window is
  ``requires_preprocessing`` — the report names the needed transform but never
  applies it;
- missing manifest metadata downgrades confidence to ``unknown`` rather than
  claiming support;
- a modality implemented but never inference-verified produces a warning,
  not a failure.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from obrian.models.capabilities import ModelCapabilities
from obrian.models.manifest import ModelManifest

if TYPE_CHECKING:
    from obrian.data.recording import BrainRecording

CompatibilityStatus = Literal["compatible", "requires_preprocessing", "incompatible", "unknown"]

_SR_TOLERANCE = 0.01  # 1% — manifests declare nominal rates, recordings jitter


@dataclass(frozen=True)
class CompatibilityFinding:
    """One compatibility observation.

    ``level``: ``"error"`` (blocks inference), ``"warning"`` (needs
    preprocessing or reduces confidence), ``"info"`` (context only).
    ``verified`` is True when the claim rests on verified manifest data
    (e.g. inference_verified), False when inferred from declared fields.
    """

    level: Literal["error", "warning", "info"]
    field: str
    message: str
    expected: Any = None
    actual: Any = None
    action: str | None = None
    verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "field": self.field,
            "message": self.message,
            "expected": self.expected,
            "actual": self.actual,
            "action": self.action,
            "verified": self.verified,
        }


@dataclass
class CompatibilityReport:
    """Structured verdict for ``model.compatibility(recording)``."""

    model: str
    recording: dict[str, Any]
    status: CompatibilityStatus
    findings: list[CompatibilityFinding] = field(default_factory=list)

    @property
    def summary(self) -> str:
        n_err = sum(1 for f in self.findings if f.level == "error")
        n_warn = sum(1 for f in self.findings if f.level == "warning")
        head = {
            "compatible": "compatible",
            "requires_preprocessing": "compatible after preprocessing",
            "incompatible": "incompatible",
            "unknown": "compatibility unknown",
        }[self.status]
        detail = f"{n_err} error(s), {n_warn} warning(s)" if self.findings else "no findings"
        return f"{self.model}: {head} ({detail})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "recording": self.recording,
            "status": self.status,
            "summary": self.summary,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


def inspect_compatibility(
    manifest: ModelManifest, recording: BrainRecording
) -> CompatibilityReport:
    """Compare ``manifest``'s declared contract with ``recording`` metadata."""
    caps = ModelCapabilities.from_manifest(manifest)
    findings: list[CompatibilityFinding] = []
    brief = {
        "modality": recording.modality,
        "sampling_rate": recording.sampling_rate,
        "n_channels": recording.n_channels,
        "duration_s": recording.duration,
        "units": recording.units,
        "source_path": str(recording.source_path) if recording.source_path else None,
        "source_format": recording.source_format,
    }
    report = CompatibilityReport(model=manifest.id, recording=brief, status="unknown")

    # -- modality -------------------------------------------------------------
    mod = recording.modality
    mod_status = caps.modality_status(mod)
    if mod_status == "unsupported":
        findings.append(
            CompatibilityFinding(
                level="error",
                field="modality",
                expected=f"one of {list(caps.modalities)}",
                actual=mod,
                message=f"Model '{manifest.id}' does not implement modality '{mod}'.",
                action="choose a model that implements this modality",
            )
        )
        report.findings = findings
        report.status = "incompatible"
        return report
    if mod_status == "unknown":
        findings.append(
            CompatibilityFinding(
                level="warning",
                field="modality",
                expected="a modality listed in the manifest",
                actual=mod,
                message=f"Manifest '{manifest.id}' declares no modalities; "
                "compatibility cannot be confirmed.",
                action="inspect the model manifest before relying on this result",
            )
        )
        report.findings = findings
        report.status = "unknown"
        return report

    if mod_status == "declared":
        findings.append(
            CompatibilityFinding(
                level="info",
                field="modality",
                expected="inference-verified support",
                actual=mod_status,
                message=f"'{mod}' is implemented but not inference-verified for '{manifest.id}'.",
                verified=False,
            )
        )

    # -- declared input contract ----------------------------------------------
    if manifest.input is None:
        findings.append(
            CompatibilityFinding(
                level="info",
                field="input",
                message="Manifest declares no input contract; only modality-level "
                "compatibility was checked.",
            )
        )
    else:
        inp = manifest.input
        _check_sampling_rate(inp.sampling_rate_hz, recording.sampling_rate, findings)
        _check_units(inp.units, recording.units, findings)
        _check_channels(inp.channels, recording.n_channels, findings)
        _check_window(inp.window, recording.duration, findings)

    report.findings = findings
    if any(f.level == "error" for f in findings):
        report.status = "incompatible"
    elif any(f.level == "warning" and f.field != "modality" for f in findings):
        report.status = "requires_preprocessing"
    elif manifest.input is None or mod_status == "declared":
        report.status = "unknown" if manifest.input is None else "compatible"
    else:
        report.status = "compatible"
    return report


def _check_sampling_rate(
    expected: float | None, actual: float | None, findings: list[CompatibilityFinding]
) -> None:
    if expected is None:
        return
    if actual is None:
        findings.append(
            CompatibilityFinding(
                level="warning",
                field="sampling_rate",
                expected=expected,
                actual=None,
                message="Recording sampling rate is unknown; cannot verify it "
                f"matches the declared {expected} Hz.",
                action="set sampling_rate via sidecar metadata or from_array()",
            )
        )
        return
    if abs(actual - expected) > expected * _SR_TOLERANCE:
        findings.append(
            CompatibilityFinding(
                level="warning",
                field="sampling_rate",
                expected=expected,
                actual=actual,
                message=f"Recording is {actual} Hz but the model declares {expected} Hz.",
                action=f"resample to {expected} Hz before inference",
            )
        )


def _check_units(
    expected: str | None, actual: str | None, findings: list[CompatibilityFinding]
) -> None:
    if expected is None or actual is None or actual == expected:
        return
    findings.append(
        CompatibilityFinding(
            level="warning",
            field="units",
            expected=expected,
            actual=actual,
            message=f"Recording units '{actual}' differ from declared '{expected}'.",
            action="convert units explicitly before inference",
        )
    )


def _check_channels(
    channels: dict[str, Any], n_channels: int | None, findings: list[CompatibilityFinding]
) -> None:
    count = channels.get("count")
    if count is None or count == "any":
        return
    if n_channels is None:
        findings.append(
            CompatibilityFinding(
                level="warning",
                field="channels",
                expected=count,
                actual=None,
                message=f"Channel count is unknown; cannot verify it matches the declared {count}.",
            )
        )
        return
    if n_channels != count:
        findings.append(
            CompatibilityFinding(
                level="warning",
                field="channels",
                expected=count,
                actual=n_channels,
                message=f"Recording has {n_channels} channels; the model declares {count}.",
                action="select/reorder channels to match the model montage",
            )
        )


def _check_window(
    window: dict[str, Any], duration: float | None, findings: list[CompatibilityFinding]
) -> None:
    seconds = window.get("duration_seconds")
    if seconds is None:
        return
    if duration is None:
        findings.append(
            CompatibilityFinding(
                level="warning",
                field="window",
                expected=seconds,
                actual=None,
                message="Recording duration is unknown; cannot verify it covers "
                f"the declared {seconds} s window.",
            )
        )
        return
    if duration + 1e-6 < float(seconds):
        findings.append(
            CompatibilityFinding(
                level="warning",
                field="window",
                expected=seconds,
                actual=round(duration, 4),
                message=f"Recording is {duration:.3f} s but the model expects a "
                f"{seconds} s window.",
                action="provide a longer recording or pad/crop explicitly",
            )
        )
