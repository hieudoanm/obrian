"""Model adapter contract. Each supported model implements this interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseModelAdapter(ABC):
    """Common interface every model adapter must implement.

    Adapters wrap the model's *original* implementation. They must not silently
    modify input data; validation errors should be raised, not worked around.
    """

    manifest: Any  # set by the loader: the ModelManifest for this adapter

    @abstractmethod
    def load(self, device: str = "auto") -> None:
        """Load model weights and initialise the model."""

    @abstractmethod
    def unload(self) -> None:
        """Release model resources."""

    @abstractmethod
    def validate_input(self, data: Any, modality: str | None = None) -> None:
        """Validate data against model requirements. Raise ValidationError."""

    @abstractmethod
    def encode(self, data: Any, **kwargs: Any) -> Any:
        """Generate model representations (embeddings/tokens)."""

    @abstractmethod
    def get_info(self) -> dict[str, Any]:
        """Return model metadata and capabilities."""
