"""OBrian: the omni runtime for open brain foundation models."""

from importlib.metadata import PackageNotFoundError, version

from obrian.compare import BrainComparator
from obrian.core.result import BatchResult, BatchStub, BrainResult
from obrian.core.runtime import BrainRuntime, ModelHandle
from obrian.data.dataset import BrainDataset
from obrian.data.recording import BrainRecording, ValidationFinding
from obrian.models.capabilities import ModelCapabilities
from obrian.models.compatibility import CompatibilityFinding, CompatibilityReport
from obrian.pipeline import BrainPipeline

try:
    __version__ = version("obrian")
except PackageNotFoundError:  # running from a source checkout without install
    __version__ = "0.0.1"

__all__ = [
    "BrainRuntime",
    "ModelHandle",
    "BrainRecording",
    "BrainDataset",
    "BrainPipeline",
    "BrainComparator",
    "BrainResult",
    "BatchResult",
    "BatchStub",
    "ModelCapabilities",
    "CompatibilityReport",
    "CompatibilityFinding",
    "ValidationFinding",
    "__version__",
]
