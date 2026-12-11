"""Consistency of public claims with the canonical manifests and release source."""

import re
from pathlib import Path

import pytest

from obrian.core.registry import Registry

REPO_ROOT = Path(__file__).resolve().parents[4]
MANIFEST_DIR = REPO_ROOT / "packages/python/src/obrian/manifests"
PUBLIC_DOCS = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "RELEASE.md",
    REPO_ROOT / "packages/python/README.md",
    *sorted((REPO_ROOT / "docs").glob("*.md")),
    *sorted((REPO_ROOT / "packages/landing/docs").glob("*.md")),
    *sorted((REPO_ROOT / "packages/landing/docs/examples").glob("*.md")),
]
CANONICAL_INSTALL = "https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz"


def test_every_manifest_declares_the_same_modalities_it_verifies():
    manifests = Registry().list()
    assert len(manifests) == 60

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
def test_public_docs_never_advertise_a_bare_pypi_install(path: Path):
    text = path.read_text()
    for line in text.splitlines():
        if re.search(r"(?:uv tool install|pip install|uv add)\s+'?obrian", line):
            # Canonical commands install an explicit source (" @ <url>" or a
            # local path); a bare package name would silently mean PyPI.
            assert " @ " in line, f"{path} advertises a PyPI-style install: {line.strip()!r}"
    if "uv tool install" in text:
        assert CANONICAL_INSTALL in text


def test_install_docs_state_pypi_is_unavailable():
    docs = (
        REPO_ROOT / "README.md",
        REPO_ROOT / "packages/python/README.md",
        REPO_ROOT / "RELEASE.md",
    )
    for path in docs:
        text = path.read_text().lower()
        assert "not published on pypi" in text or "not on pypi" in text, path


def test_every_manifest_is_listed_in_public_model_tables():
    ids = {manifest.id for manifest in Registry().list()}
    docs = (
        REPO_ROOT / "README.md",
        REPO_ROOT / "RELEASE.md",
        REPO_ROOT / "packages/python/README.md",
    )
    for path in docs:
        text = path.read_text()
        missing = sorted(model_id for model_id in ids if model_id not in text)
        assert not missing, f"{path} does not mention {missing}"


def test_manifest_directory_matches_registry():
    on_disk = {path.stem for path in MANIFEST_DIR.glob("*.yaml")}
    assert on_disk == {manifest.id for manifest in Registry().list()}
