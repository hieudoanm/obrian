"""Local model registry.

Manifests ship inside the package (``obrian/manifests/*.yaml``) and
describe every model the runtime knows about. Installed state is tracked
separately under ``~/.obrian/models/<id>/`` by the ModelManager
(legacy ``~/.open-brain`` installs are reused when present).

Design note: the registry is deliberately just "load YAML manifests from a
directory". A remote catalogue can later provide additional manifest files
without changing this code.
"""

from __future__ import annotations

from pathlib import Path

from obrian.core.exceptions import ModelNotFoundError
from obrian.models.manifest import ModelManifest


def bundled_manifests_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "manifests"


class Registry:
    def __init__(self, extra_dirs: list[Path] | None = None) -> None:
        self._manifests: dict[str, ModelManifest] = {}
        dirs = [bundled_manifests_dir(), *(extra_dirs or [])]
        for d in dirs:
            if not d.is_dir():
                continue
            for path in sorted(d.rglob("*.yaml")) + sorted(d.rglob("*.yml")):
                manifest = ModelManifest.from_yaml(path)
                self._manifests[manifest.id] = manifest

    def list(self) -> list[ModelManifest]:
        return sorted(self._manifests.values(), key=lambda m: m.id)

    def get(self, model_id: str) -> ModelManifest:
        try:
            return self._manifests[model_id]
        except KeyError:
            raise ModelNotFoundError(
                f"Model '{model_id}' not found in registry. "
                f"Available: {', '.join(sorted(self._manifests)) or '(none)'}"
            ) from None

    def search(self, query: str | None = None) -> list[ModelManifest]:
        manifests = self.list()
        if not query:
            return manifests
        q = query.lower()
        return [
            m
            for m in manifests
            if q in m.id.lower()
            or q in m.name.lower()
            or q in (m.description or "").lower()
            or any(q in mod for mod in m.modalities)
        ]
