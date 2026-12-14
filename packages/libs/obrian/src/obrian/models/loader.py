"""Instantiate a model adapter from its manifest."""

from __future__ import annotations

import importlib
from typing import Any

from obrian.core.exceptions import AdapterImportError, AdapterMetadataError
from obrian.models.base import BaseModelAdapter
from obrian.models.manifest import ModelManifest


def import_adapter_class(manifest: ModelManifest) -> type[BaseModelAdapter]:
    """Resolve the adapter class named in the manifest.

    Metadata problems and import failures are raised as distinct,
    structured exceptions so ``obrian inspect`` can report them honestly
    without confusing a broken adapter with a missing optional dependency.
    """
    module_name = manifest.adapter.get("module")
    class_name = manifest.adapter.get("class")
    if not module_name or not class_name:
        raise AdapterMetadataError(
            f"Manifest '{manifest.id}' has no adapter configured. "
            "Expected adapter.module and adapter.class."
        )
    try:
        module: Any = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise AdapterImportError(
            f"Could not import adapter module '{module_name}': {exc}",
            missing_module=exc.name,
        ) from exc
    except ImportError as exc:
        raise AdapterImportError(f"Could not import adapter module '{module_name}': {exc}") from exc
    try:
        cls = getattr(module, class_name)
    except AttributeError as exc:
        raise AdapterMetadataError(
            f"Adapter module '{module_name}' has no class '{class_name}'."
        ) from exc
    if not isinstance(cls, type):
        raise AdapterMetadataError(f"Adapter target '{module_name}.{class_name}' is not a class.")
    return cls


def load_adapter(manifest: ModelManifest, model_dir=None) -> BaseModelAdapter:
    """Import and instantiate the adapter class named in the manifest."""
    cls = import_adapter_class(manifest)
    adapter = cls(model_dir=model_dir)
    adapter.manifest = manifest
    return adapter
