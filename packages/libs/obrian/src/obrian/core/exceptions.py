"""Structured runtime exceptions."""

from __future__ import annotations


class OpenBrainError(Exception):
    """Base class for all runtime errors."""


class ModelNotFoundError(OpenBrainError):
    """Requested model is not in the registry or not installed."""


class ModelNotInstalledError(OpenBrainError):
    """Model exists in the registry but its checkpoint is not downloaded."""


class AlreadyInstalledError(OpenBrainError):
    """Model is already installed."""


class DownloadError(OpenBrainError):
    """Checkpoint download failed."""


class IntegrityError(OpenBrainError):
    """Downloaded artifact failed verification."""


class DeviceError(OpenBrainError):
    """Requested compute device is unavailable."""


class ModelDependencyError(OpenBrainError):
    """An optional upstream dependency required by a model is missing."""


class AdapterMetadataError(OpenBrainError):
    """A manifest does not identify a usable adapter module/class."""


class AdapterImportError(OpenBrainError):
    """Importing an adapter module failed.

    ``missing_module`` is set for ``ModuleNotFoundError`` so callers can tell
    a genuinely missing optional dependency apart from a broken adapter import.
    """

    def __init__(self, message: str, *, missing_module: str | None = None) -> None:
        super().__init__(message)
        self.missing_module = missing_module


class ValidationError(OpenBrainError):
    """Input data failed validation against model requirements."""


class NotLoadedError(OpenBrainError):
    """Model is not currently loaded."""


class UnsupportedCapabilityError(OpenBrainError):
    """The model does not support the requested capability."""


# -- SDK v0.2 public error hierarchy -----------------------------------------
# These sit on top of the base errors above; existing exceptions keep working.


class RecordingError(OpenBrainError):
    """Base class for recording loading/inspection failures."""


class RecordingFormatError(RecordingError):
    """The recording file/array could not be parsed."""


class RecordingValidationError(RecordingError, ValidationError):
    """A recording failed structural or scientific validation."""


class ModelExecutionError(OpenBrainError):
    """Inference failed inside an adapter."""


class ModelLoadError(OpenBrainError):
    """Adapter initialisation failed while loading a model."""


class DatasetError(OpenBrainError):
    """A BrainDataset could not be constructed or scanned."""


class CompatibilityError(OpenBrainError):
    """Compatibility inspection itself failed (not a negative verdict)."""


class BatchExecutionError(ModelExecutionError):
    """One or more recordings failed during batch inference."""


class PipelineError(OpenBrainError):
    """A BrainPipeline run failed."""


class ComparatorError(OpenBrainError):
    """A BrainComparator run failed."""


class ResultSerializationError(OpenBrainError):
    """A BrainResult could not be exported."""


# -- remote client ------------------------------------------------------------


class RemoteConnectionError(OpenBrainError):
    """The remote OBrian server could not be reached."""


class RemoteAPIError(OpenBrainError):
    """The server returned an error response.

    ``status_code`` and ``request_id`` (when the server provides one) are
    attached for diagnostics.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id


class JobNotFoundError(RemoteAPIError):
    """A remote job id does not exist (reserved for future job endpoints)."""
