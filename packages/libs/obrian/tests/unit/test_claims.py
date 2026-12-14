"""Consistency of public claims with the canonical manifests and release source."""

import re
from pathlib import Path

import pytest

from obrian.core.registry import Registry

REPO_ROOT = Path(__file__).resolve().parents[5]
MANIFEST_DIR = REPO_ROOT / "packages/libs/obrian/src/obrian/manifests"
PUBLIC_DOCS = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "RELEASE.md",
    REPO_ROOT / "packages/libs/obrian/README.md",
    *sorted((REPO_ROOT / "docs").glob("*.md")),
    *sorted((REPO_ROOT / "packages/landing/docs").glob("*.md")),
    *sorted((REPO_ROOT / "packages/landing/docs/examples").glob("*.md")),
]


def test_every_manifest_declares_the_same_modalities_it_verifies():
    manifests = Registry().list()
    assert len(manifests) == 155

    for manifest in manifests:
        modalities = set(manifest.modalities)
        published = set(manifest.published_modalities or manifest.modalities)
        assert modalities <= published, manifest.id
        assert modalities <= set(manifest.verification) <= published, manifest.id


def test_inference_claims_never_exceed_evidence():
    for manifest in Registry().list():
        for _modality, verification in manifest.verification.items():
            if verification.inference_verified:
                assert verification.implemented, manifest.id
                assert verification.tested, manifest.id
                assert verification.hardware_verified, manifest.id
            else:
                assert verification.hardware_verified == [], manifest.id
                assert not verification.inference_verified, manifest.id


def test_published_upstream_modalities_are_not_silently_implemented():
    brainomni = Registry().get("brainomni-base")
    assert brainomni.published_modalities == ["eeg", "meg"]
    assert brainomni.modalities == ["eeg"]
    assert brainomni.verification["meg"].implemented is False
    assert brainomni.verification["meg"].inference_verified is False


def test_multimodal_verification_is_per_modality():
    for model_id in ("universal-brain-base", "brainof"):
        manifest = Registry().get(model_id)
        verified = {
            modality
            for modality, verification in manifest.verification.items()
            if verification.inference_verified
        }
        assert verified == {"eeg"}, model_id
        assert set(manifest.modalities) - verified, model_id


@pytest.mark.parametrize("path", PUBLIC_DOCS, ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_public_docs_install_from_pypi_not_github_assets(path: Path):
    text = path.read_text()
    assert "releases/download" not in text, f"{path} points at GitHub release assets"
    for line in text.splitlines():
        if re.search(r"(?:uv tool install|pip install|uv add)\s+'?obrian", line):
            # Canonical commands install from PyPI — a bare package name or
            # `obrian[extras]`; pinning to a URL would bypass the index.
            assert " @ http" not in line, f"{path} pins a non-PyPI install: {line.strip()!r}"


def test_install_docs_state_pypi_is_available():
    docs = (
        REPO_ROOT / "README.md",
        REPO_ROOT / "packages/libs/obrian/README.md",
        REPO_ROOT / "RELEASE.md",
    )
    for path in docs:
        text = path.read_text().lower()
        assert "pypi.org/project/obrian" in text, path


def test_every_manifest_is_listed_in_public_model_tables():
    ids = {manifest.id for manifest in Registry().list()}
    docs = (
        REPO_ROOT / "README.md",
        REPO_ROOT / "RELEASE.md",
        REPO_ROOT / "packages/libs/obrian/README.md",
        REPO_ROOT / "docs/00-overview.md",
    )
    for path in docs:
        text = path.read_text()
        missing = sorted(model_id for model_id in ids if model_id not in text)
        assert not missing, f"{path} does not mention {missing}"


def test_manifest_directory_matches_registry():
    on_disk = {path.stem for path in MANIFEST_DIR.rglob("*.yaml")}
    assert on_disk == {manifest.id for manifest in Registry().list()}
