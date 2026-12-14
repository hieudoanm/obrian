"""Loader for ``tests/fixtures/registry.yaml``.

Fixtures are fetched on first use into the cache dir (``default_dir`` in
the registry, overridable via ``OBRIAN_FIXTURE_DIR``), verified against
the recorded sha256, and never committed to the repo.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
import yaml

REGISTRY = Path(__file__).parent / "fixtures" / "registry.yaml"
DEFAULT_CACHE = Path.home() / ".cache" / "obrian-test-fixtures"
MNE_BASE = "https://raw.githubusercontent.com/mne-tools/mne-python/main/"


def _registry() -> dict:
    return yaml.safe_load(REGISTRY.read_text())


def _cache_dir() -> Path:
    return Path(os.environ.get("OBRIAN_FIXTURE_DIR", DEFAULT_CACHE))


def fixture_dir(fixture_id: str) -> Path:
    """Download (once) and return the fixture's directory."""
    entry = _registry()["fixtures"][fixture_id]
    d = _cache_dir() / fixture_id
    d.mkdir(parents=True, exist_ok=True)
    for spec in entry["files"]:
        name = Path(spec.get("path") or spec["url"]).name
        dest = d / name
        if not dest.exists():
            import urllib.request

            url = spec.get("url") or MNE_BASE + spec["path"]
            urllib.request.urlretrieve(url, dest)
        got = hashlib.sha256(dest.read_bytes()).hexdigest()
        if got != spec["sha256"]:
            dest.unlink(missing_ok=True)
            raise AssertionError(f"checksum mismatch for {name}: {got}")
    return d


def fixture_path(fixture_id: str, filename: str | None = None) -> Path:
    entry = _registry()["fixtures"][fixture_id]
    if filename:
        return fixture_dir(fixture_id) / filename
    specs = entry["files"]
    # prefer a .vhdr when present so BrainVision triplets resolve
    for suffix in (".vhdr",):
        for spec in specs:
            name = Path(spec.get("path") or spec["url"]).name
            if name.endswith(suffix):
                return fixture_dir(fixture_id) / name
    name = Path(specs[0].get("path") or specs[0]["url"]).name
    return fixture_dir(fixture_id) / name


@pytest.fixture
def fixture_available():
    """Return a checker: fixture_available('eeg-edf') → bool."""

    def check(fixture_id: str) -> bool:
        try:
            fixture_dir(fixture_id)
            return True
        except Exception:
            return False

    return check
