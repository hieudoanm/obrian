"""Model inspection: metadata-only by default, runtime diagnostics on demand.

``inspect_model`` never downloads or loads weights — it reads the manifest,
pull-time install metadata and the adapter's unloaded ``get_info()``.
``runtime_diagnostics`` is the explicit opt-in path that loads weights and
always unloads afterwards.
"""

from __future__ import annotations

import importlib.metadata
import re
from pathlib import Path
from typing import Any

from obrian.core.exceptions import (
    AdapterImportError,
    AdapterMetadataError,
    ModelDependencyError,
)
from obrian.core.model_manager import ModelManager
from obrian.core.runtime import BrainRuntime

_RUNTIME_PKGS = (
    "torch",
    "mne",
    "braindecode",
    "transformers",
    "huggingface_hub",
    "universal-brain",
    "neuroai",
)

# Import name -> distribution name, for the dependencies that appear in the
# manifests. Extend this when a new optional model family is added.
_IMPORT_TO_DISTRIBUTION = {
    "torch": "torch",
    "torchvision": "torchvision",
    "mne": "mne",
    "braindecode": "braindecode",
    "transformers": "transformers",
    "huggingface_hub": "huggingface_hub",
    "universal_brain": "universal-brain",
    "neuroai": "neuroai",
    "timm": "timm",
    "einops": "einops",
    "numpy": "numpy",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
}

_DEP_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def _safe_message(exc: BaseException) -> str:
    """One line, without tracebacks or the user's home-directory path."""
    message = " ".join(str(exc).split())
    home = str(Path.home())
    if len(home) > 1:
        message = message.replace(home, "~")
    return message


def _error_info(stage: str, exc: BaseException) -> dict[str, Any]:
    info: dict[str, Any] = {
        "stage": stage,
        "category": "implementation_error",
        "type": type(exc).__name__,
        "message": _safe_message(exc),
    }
    if isinstance(exc, ModelDependencyError):
        info["category"] = "missing_dependency"
    elif isinstance(exc, AdapterMetadataError):
        info["category"] = "metadata_unavailable"
    elif isinstance(exc, AdapterImportError):
        info["category"] = "import_failure"
        if exc.missing_module:
            info["missing_module"] = exc.missing_module
    elif isinstance(exc, ModuleNotFoundError):
        info["category"] = "missing_dependency"
        if exc.name:
            info["missing_module"] = exc.name
    elif isinstance(exc, ImportError):
        info["category"] = "import_failure"
    return info


def _declared_dependency_names(manifest: Any) -> set[str]:
    names: set[str] = set()
    for dependency in manifest.requirements.dependencies:
        match = _DEP_NAME_RE.match(dependency.strip())
        if match:
            names.add(match.group(1).lower())
    return names


def _looks_like_optional_dependency(manifest: Any, module: str | None) -> bool:
    """Only treat a missing module as an optional dependency when declared.

    A missing *internal* module (a typo in the adapter, a bad relative import)
    is an adapter defect, not a missing optional dependency.
    """
    if not module:
        return False
    root = module.split(".", 1)[0]
    distribution = _IMPORT_TO_DISTRIBUTION.get(root)
    declared = _declared_dependency_names(manifest)
    candidates = {root.lower()}
    if distribution:
        candidates.add(distribution.lower())
    return bool(candidates & declared)


def _adapter_info(manifest: Any, model_dir: Path | None) -> dict[str, Any]:
    """Import + instantiate the adapter and read its declared metadata.

    Construction is demonstrably lightweight for every bundled adapter: the
    heavy imports and checkpoint reads live in ``load()``, never ``__init__``
    or ``get_info()``.
    """
    from obrian.models.loader import load_adapter

    try:
        adapter = load_adapter(manifest, model_dir=model_dir)
        return {"status": "ok", "info": adapter.get_info(), "error": None}
    except AdapterMetadataError as exc:
        return {
            "status": "metadata_unavailable",
            "info": None,
            "error": _error_info("adapter_metadata", exc),
        }
    except AdapterImportError as exc:
        category = (
            "missing_dependency"
            if _looks_like_optional_dependency(manifest, exc.missing_module)
            else "import_failure"
        )
        error = _error_info("adapter_import", exc)
        error["category"] = category
        return {"status": category, "info": None, "error": error}
    except (ModuleNotFoundError, ImportError) as exc:
        module = exc.name if isinstance(exc, ModuleNotFoundError) else None
        category = (
            "missing_dependency"
            if _looks_like_optional_dependency(manifest, module)
            else "import_failure"
        )
        error = _error_info("adapter_import", exc)
        error["category"] = category
        return {"status": category, "info": None, "error": error}
    except ModelDependencyError as exc:
        return {
            "status": "missing_dependency",
            "info": None,
            "error": _error_info("adapter_metadata", exc),
        }
    except Exception as exc:  # noqa: BLE001 - surfaced as structured evidence
        return {
            "status": "implementation_error",
            "info": None,
            "error": _error_info("adapter_get_info", exc),
        }


def inspect_model(manager: ModelManager, model_id: str) -> dict[str, Any]:
    """Full model description without touching checkpoint weights."""
    manifest = manager.get_manifest(model_id)
    installed = manager.is_installed(model_id)
    data = manifest.model_dump(mode="json")
    data["installed"] = installed
    if installed:
        meta = manager.install_metadata(model_id)
        data["integrity"] = meta.get("integrity")
        data["checkpoint_sha256"] = manager.checkpoint_hashes(model_id) or None
        data["artifact_revisions"] = manager.artifact_revisions(model_id) or None

    data["adapter"] = _adapter_info(
        manifest,
        manager.model_dir(model_id) if installed else None,
    )
    data["requirements"] = {
        "python": manifest.requirements.python,
        "dependencies": manifest.requirements.dependencies,
    }
    return data


def runtime_diagnostics(
    runtime: BrainRuntime, model_id: str, device: str = "auto"
) -> dict[str, Any]:
    """Load the model and report live state; always unloads afterwards."""
    try:
        handle = runtime.load(model_id, device=device)
    except Exception as exc:  # noqa: BLE001 - diagnostics are structured output
        return {
            "id": model_id,
            "loaded": False,
            "unloaded": False,
            "error": _error_info("load", exc),
        }

    diagnostics: dict[str, Any] = {
        "id": model_id,
        "loaded": True,
        "device": {
            "requested": handle.device.requested,
            "resolved": handle.device.resolved,
            "backend": handle.device.backend,
        },
        "adapter_info": None,
        "checkpoint_sha256": handle.checkpoint_hashes or None,
        "checkpoint_revisions": handle.checkpoint_revisions or None,
        "dependencies": {pkg: _version(pkg) for pkg in _RUNTIME_PKGS},
    }
    try:
        try:
            diagnostics["adapter_info"] = handle.adapter.get_info()
        except Exception as exc:  # noqa: BLE001 - include structured evidence
            error = _error_info("get_info", exc)
            if isinstance(exc, ModelDependencyError):
                error["category"] = "missing_dependency"
            diagnostics["error"] = error
    finally:
        try:
            runtime.unload(model_id)
            diagnostics["unloaded"] = True
        except Exception as exc:  # noqa: BLE001 - unload failure must be reported
            diagnostics["unloaded"] = False
            diagnostics.setdefault("warnings", []).append(_error_info("unload", exc))
    return diagnostics
