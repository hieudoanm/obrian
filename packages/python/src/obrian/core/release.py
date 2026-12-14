"""Canonical release/install metadata and release-integrity checks.

OBrian is distributed as GitHub release assets, not from PyPI. Keep every
user-facing install hint pointing at the same canonical source so a stale
``pip install obrian`` suggestion cannot creep back in.

This module is also the single implementation of the release guard used by
CI: it validates versioned Git tags, built distribution names and the
version advertised in ``RELEASE.md`` before anything is published.
"""

from __future__ import annotations

import argparse
import re
import sys
import tarfile
import zipfile
from pathlib import Path

PACKAGE_NAME = "obrian"
PROJECT_URL = "https://github.com/hieudoanm/obrian"
RELEASE_DOWNLOAD_BASE = f"{PROJECT_URL}/releases/download"
LATEST_RELEASE_TAG = "latest"
LATEST_TARBALL_NAME = f"{PACKAGE_NAME}.tar.gz"
LATEST_TARBALL_URL = f"{RELEASE_DOWNLOAD_BASE}/{LATEST_RELEASE_TAG}/{LATEST_TARBALL_NAME}"

_SEMVER = r"\d+\.\d+\.\d+"
_TAG_RE = re.compile(rf"^v({_SEMVER})$")
_WHEEL_RE = re.compile(rf"^{PACKAGE_NAME}-({_SEMVER})-py3-none-any\.whl$")
_SDIST_RE = re.compile(rf"^{PACKAGE_NAME}-({_SEMVER})\.tar\.gz$")


class ReleaseValidationError(ValueError):
    """A tag, distribution or release note disagrees with the package version."""


def _extras_suffix(extras: tuple[str, ...] | list[str]) -> str:
    clean = [e.strip() for e in extras if e.strip()]
    return f"[{','.join(clean)}]" if clean else ""


def install_command(
    *extras: str,
    source: str = LATEST_TARBALL_URL,
    tool: str = "uv tool install",
) -> str:
    """Canonical ``uv`` install command for a release asset and extras."""
    spec = f"{PACKAGE_NAME}{_extras_suffix(extras)} @ {source}"
    return f"{tool} '{spec}'"


def install_hint(*extras: str) -> str:
    """Human-readable hint for an error message (never a PyPI command)."""
    return f"install with: {install_command(*extras)}"


def wheel_name(version: str) -> str:
    return f"{PACKAGE_NAME}-{version}-py3-none-any.whl"


def sdist_name(version: str) -> str:
    return f"{PACKAGE_NAME}-{version}.tar.gz"


def versioned_wheel_url(version: str) -> str:
    return f"{RELEASE_DOWNLOAD_BASE}/v{version}/{wheel_name(version)}"


def versioned_sdist_url(version: str) -> str:
    return f"{RELEASE_DOWNLOAD_BASE}/v{version}/{sdist_name(version)}"


def version_from_tag(tag: str) -> str:
    """Return the package version encoded in a ``vX.Y.Z`` tag."""
    match = _TAG_RE.fullmatch(tag)
    if match is None:
        raise ReleaseValidationError(
            f"Tag '{tag}' is not a versioned tag (expected vX.Y.Z, e.g. v0.0.1)."
        )
    return match.group(1)


def validate_tag(tag: str, version: str) -> str:
    """Fail when a release tag and the package version disagree."""
    tag_version = version_from_tag(tag)
    if tag_version != version:
        raise ReleaseValidationError(
            f"Tag '{tag}' implies version {tag_version}, but the package declares "
            f"{version}. Bump the package version or retag."
        )
    return tag_version


def expected_distributions(version: str) -> tuple[str, str]:
    return wheel_name(version), sdist_name(version)


def _metadata_name_version(text: str) -> tuple[str | None, str | None]:
    name = None
    version = None
    for line in text.splitlines():
        if not line.strip():
            break
        if line.startswith("Name: "):
            name = line.removeprefix("Name: ").strip()
        elif line.startswith("Version: "):
            version = line.removeprefix("Version: ").strip()
    return name, version


def _validate_metadata(label: str, text: str, version: str) -> None:
    name, found = _metadata_name_version(text)
    if name != PACKAGE_NAME:
        raise ReleaseValidationError(
            f"{label} declares package name {name!r}, expected {PACKAGE_NAME!r}."
        )
    if found != version:
        raise ReleaseValidationError(f"{label} declares version {found!r}, expected {version!r}.")


def _wheel_metadata(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        candidates = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        if not candidates:
            raise ReleaseValidationError(f"{path.name} has no dist-info/METADATA.")
        return archive.read(candidates[0]).decode("utf-8", errors="replace")


def _sdist_metadata(path: Path) -> str:
    with tarfile.open(path, "r:gz") as archive:
        candidates = [m for m in archive.getmembers() if m.name.endswith("/PKG-INFO")]
        if not candidates:
            raise ReleaseValidationError(f"{path.name} has no PKG-INFO.")
        extracted = archive.extractfile(candidates[0])
        if extracted is None:
            raise ReleaseValidationError(f"{path.name} PKG-INFO is unreadable.")
        return extracted.read().decode("utf-8", errors="replace")


def validate_dist_dir(dist_dir: Path | str, version: str) -> tuple[str, str]:
    """Validate that a build directory contains the expected named artifacts.

    Checks both filenames and embedded metadata (wheel ``METADATA`` and sdist
    ``PKG-INFO``) so a mislabelled distribution cannot be published.
    """
    directory = Path(dist_dir)
    wheel = directory / wheel_name(version)
    sdist = directory / sdist_name(version)
    missing = [p.name for p in (wheel, sdist) if not p.is_file()]
    if missing:
        raise ReleaseValidationError(
            f"Missing expected distribution(s) in {directory}: {', '.join(missing)}."
        )
    _validate_metadata(wheel.name, _wheel_metadata(wheel), version)
    _validate_metadata(sdist.name, _sdist_metadata(sdist), version)
    return wheel.name, sdist.name


def advertised_versions(text: str) -> set[str]:
    """Versions explicitly advertised by install commands or version output."""
    patterns = (
        rf"{PACKAGE_NAME}-({_SEMVER})(?:-py3-none-any\.whl|\.tar\.gz)",
        rf"/releases/download/v({_SEMVER})/",
        rf"{PACKAGE_NAME} version[^\n]*?->\s*({_SEMVER})",
        rf"#\s*OBrian\s+v({_SEMVER})",
    )
    found: set[str] = set()
    for pattern in patterns:
        found.update(re.findall(pattern, text))
    return found


def validate_release_notes(text: str, version: str) -> str:
    """Fail when release notes advertise a version other than the built one."""
    advertised = advertised_versions(text)
    stale = sorted(advertised - {version})
    if stale:
        raise ReleaseValidationError(
            "Release notes advertise version(s) "
            f"{', '.join(stale)}, but the package version is {version}."
        )
    return version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate OBrian release integrity.")
    parser.add_argument("--version", help="Package version (defaults to installed obrian)")
    parser.add_argument("--tag", help="Git tag to validate, e.g. v0.0.1")
    parser.add_argument("--dist-dir", help="Directory containing built distributions")
    parser.add_argument("--notes-file", help="Release notes file to validate")
    args = parser.parse_args(argv)

    if args.version:
        version = args.version
    else:
        from obrian import __version__

        version = __version__

    try:
        if args.tag:
            validate_tag(args.tag, version)
        if args.notes_file:
            validate_release_notes(Path(args.notes_file).read_text(), version)
        if args.dist_dir:
            validate_dist_dir(args.dist_dir, version)
    except (ReleaseValidationError, OSError, zipfile.BadZipFile, tarfile.TarError) as exc:
        print(f"release validation failed: {exc}", file=sys.stderr)
        return 1

    print(f"release validation OK: obrian {version}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through CI
    raise SystemExit(main())
