"""Model manifest: declarative description of a supported model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class Artifact(BaseModel):
    name: str
    source: Literal["huggingface", "url", "local"] = "huggingface"
    repository: str | None = None
    revision: str | None = None
    filename: str | None = None


class Requirements(BaseModel):
    python: str = ">=3.12"
    dependencies: list[str] = Field(default_factory=list)


class LicenseInfo(BaseModel):
    code: str = "unknown"
    weights: str = "unknown"


class InputSpec(BaseModel):
    """What the model actually consumes — declared upstream contract."""

    representation: str | None = None  # continuous_timeseries | epochs | volume | parcels
    sampling_rate_hz: float | None = None
    units: str | None = None
    channels: dict[str, Any] = Field(default_factory=dict)  # count/kind/montage
    window: dict[str, Any] = Field(default_factory=dict)  # duration_seconds etc.


class PreprocessingSpec(BaseModel):
    """Declared upstream preprocessing — the runtime must not invent it."""

    resampling: str | None = None
    normalization: str | None = None
    scaling: str | None = None
    filters: list[str] = Field(default_factory=list)


class HardwareStatus(BaseModel):
    """Verified device compatibility — only claim what was actually run."""

    cpu: Literal["verified", "unverified", "unsupported"] = "unverified"
    mps: Literal["verified", "unverified", "unsupported"] = "unverified"
    cuda: Literal["verified", "unverified", "unsupported"] = "unverified"


class ModalityVerification(BaseModel):
    """Per-modality verification — each flag is a distinct claim.

    implemented:          the adapter accepts this modality.
    tested:               covered by automated (weight-free) tests.
    inference_verified:   real checkpoint inference succeeded (examples/models/).
    hardware_verified:    devices on which that inference actually ran.
    """

    implemented: bool = True
    tested: bool = False
    inference_verified: bool = False
    hardware_verified: list[str] = Field(default_factory=list)


class ModelManifest(BaseModel):
    id: str
    name: str
    version: str = "latest"
    provider: str | None = None
    description: str | None = None

    source: dict[str, Any] = Field(default_factory=dict)
    architecture: dict[str, Any] = Field(default_factory=dict)

    # Published: claimed by the upstream model. For most models this is
    # identical to ``modalities`` (what the OBrian adapter implements), but
    # keeping it explicit prevents an adapter from silently narrowing the
    # upstream claim (e.g. BrainOmni publishes EEG + MEG, v0.1 implements EEG).
    published_modalities: list[str] = Field(default_factory=list)
    modalities: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)

    adapter: dict[str, str] = Field(default_factory=dict)
    artifacts: list[Artifact] = Field(default_factory=list)

    requirements: Requirements = Field(default_factory=Requirements)
    license: LicenseInfo = Field(default_factory=LicenseInfo)

    input: InputSpec | None = None
    preprocessing: PreprocessingSpec | None = None
    hardware: HardwareStatus | None = None
    # modality -> verification status; absent modalities are unpublished claims
    verification: dict[str, ModalityVerification] = Field(default_factory=dict)
    upstream_revision: str | None = None  # pinned upstream commit, if known

    supported_devices: list[str] = Field(default_factory=lambda: ["cpu", "mps", "cuda"])
    status: Literal["stable", "experimental", "deprecated"] = "experimental"

    @classmethod
    def from_yaml(cls, path: Path) -> ModelManifest:
        return cls.model_validate(yaml.safe_load(path.read_text()))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelManifest:
        return cls.model_validate(data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)
