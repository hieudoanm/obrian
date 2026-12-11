"""Structured model capabilities derived from a manifest.

``ModelCapabilities`` is the typed view over the declarative manifest fields
(``modalities``, ``capabilities``, ``input``, ``preprocessing``, ``hardware``,
``verification``). It never invents support: a field the manifest does not
declare stays ``None``/empty, and per-modality claims keep their verification
level so callers can distinguish *verified* from *declared* support.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from obrian.models.manifest import ModelManifest

Verification = Literal["verified", "declared", "unknown", "unsupported"]


@dataclass(frozen=True)
class ModelCapabilities:
    """What a model declares it can do, with verification levels attached.

    ``modalities``/``tasks`` list *implemented* claims. ``verification`` maps
    each modality to ``"verified"`` (real inference ran), ``"declared"``
    (adapter implements it but inference is unverified), ``"unsupported"``
    (published upstream but not implemented here) or is absent (unknown).
    """

    model_id: str
    modalities: tuple[str, ...] = ()
    published_modalities: tuple[str, ...] = ()
    tasks: tuple[str, ...] = ()
    supported_devices: tuple[str, ...] = ()
    representation: str | None = None
    sampling_rate_hz: float | None = None
    units: str | None = None
    channel_count: int | None = None
    window_seconds: float | None = None
    preprocessing: dict[str, Any] = field(default_factory=dict)
    hardware: dict[str, str] = field(default_factory=dict)
    verification: dict[str, Verification] = field(default_factory=dict)
    status: str = "experimental"

    @classmethod
    def from_manifest(cls, manifest: ModelManifest) -> ModelCapabilities:
        inp = manifest.input
        channels = (inp.channels if inp else {}) or {}
        window = (inp.window if inp else {}) or {}
        verification: dict[str, Verification] = {}
        for mod, v in (manifest.verification or {}).items():
            if not v.implemented:
                verification[mod] = "unsupported"
            elif v.inference_verified:
                verification[mod] = "verified"
            else:
                verification[mod] = "declared"
        for mod in manifest.published_modalities:
            if mod not in manifest.modalities and mod not in verification:
                verification[mod] = "unsupported"
        return cls(
            model_id=manifest.id,
            modalities=tuple(manifest.modalities),
            published_modalities=tuple(manifest.published_modalities),
            tasks=tuple(manifest.capabilities),
            supported_devices=tuple(manifest.supported_devices),
            representation=inp.representation if inp else None,
            sampling_rate_hz=inp.sampling_rate_hz if inp else None,
            units=inp.units if inp else None,
            channel_count=channels.get("count"),
            window_seconds=window.get("duration_seconds"),
            preprocessing=(
                manifest.preprocessing.model_dump(exclude_none=True)
                if manifest.preprocessing
                else {}
            ),
            hardware=(manifest.hardware.model_dump(exclude_none=True) if manifest.hardware else {}),
            verification=verification,
            status=manifest.status,
        )

    def modality_status(self, modality: str) -> Verification:
        """Verification level for ``modality``.

        ``"unknown"`` only when the manifest declares no modalities at all;
        a modality absent from a manifest that does declare support is
        ``"unsupported"`` — the adapter does not implement it.
        """
        if modality in self.modalities:
            return self.verification.get(modality, "declared")
        if modality in self.verification:
            return self.verification[modality]
        if self.modalities or self.published_modalities:
            return "unsupported"
        return "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "modalities": list(self.modalities),
            "published_modalities": list(self.published_modalities),
            "tasks": list(self.tasks),
            "supported_devices": list(self.supported_devices),
            "representation": self.representation,
            "sampling_rate_hz": self.sampling_rate_hz,
            "units": self.units,
            "channel_count": self.channel_count,
            "window_seconds": self.window_seconds,
            "preprocessing": dict(self.preprocessing),
            "hardware": dict(self.hardware),
            "verification": dict(self.verification),
            "status": self.status,
        }
