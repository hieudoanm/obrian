"""Runtime configuration and filesystem layout."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_ROOT = Path.home() / ".obrian"
LEGACY_ROOT = Path.home() / ".open-brain"


class Config:
    """User-level configuration. Everything lives under one root directory.

    ``OBRIAN_HOME`` (legacy ``OPEN_BRAIN_HOME``) overrides the root. When the
    new ``~/.obrian`` does not exist yet but the legacy ``~/.open-brain``
    does, the legacy directory is reused so existing installs carry over.
    """

    def __init__(self, root: Path | None = None) -> None:
        env = os.environ.get("OBRIAN_HOME") or os.environ.get("OPEN_BRAIN_HOME")
        if env:
            self.root = Path(env)
        elif root is not None:
            self.root = root
        elif DEFAULT_ROOT.exists() or not LEGACY_ROOT.exists():
            self.root = DEFAULT_ROOT
        else:
            self.root = LEGACY_ROOT

    @property
    def config_file(self) -> Path:
        return self.root / "config.yaml"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def state_file(self) -> Path:
        return self.root / "runtime-state.json"

    @property
    def registry_file(self) -> Path:
        return self.models_dir / "registry.json"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    # -- optional runtime settings (env > default; constructor args win) ------

    @property
    def default_device(self) -> str:
        return os.environ.get("OBRIAN_DEVICE", "auto")

    @property
    def api_url(self) -> str:
        return os.environ.get("OBRIAN_API_URL", "http://127.0.0.1:11435")

    @property
    def request_timeout(self) -> float:
        try:
            return float(os.environ.get("OBRIAN_TIMEOUT", "600"))
        except ValueError:
            return 600.0

    def ensure_dirs(self) -> None:
        for d in (self.models_dir, self.cache_dir, self.logs_dir, self.results_dir):
            d.mkdir(parents=True, exist_ok=True)
