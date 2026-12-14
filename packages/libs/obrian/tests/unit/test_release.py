"""Release integrity: install source, tags, artifact names and notes."""

import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from obrian.core.release import (
    LATEST_TARBALL_URL,
    ReleaseValidationError,
    advertised_versions,
    expected_distributions,
    install_command,
    install_hint,
    main,
    validate_dist_dir,
    validate_release_notes,
    validate_tag,
    versioned_sdist_url,
    versioned_wheel_url,
)

VERSION = "0.0.1"


def test_install_commands_use_the_github_release_tarball():
    command = install_command("hf", "models")
    assert command.startswith("uv tool install 'obrian[hf,models] @ ")
    assert LATEST_TARBALL_URL in command
    assert "pypi" not in install_command().lower()
    assert "http" in install_hint("hf")


def test_versioned_asset_urls_and_names():
    assert expected_distributions(VERSION) == (
        f"obrian-{VERSION}-py3-none-any.whl",
        f"obrian-{VERSION}.tar.gz",
    )
    assert versioned_wheel_url(VERSION).endswith(f"/v{VERSION}/obrian-{VERSION}-py3-none-any.whl")
    assert versioned_sdist_url(VERSION).endswith(f"/v{VERSION}/obrian-{VERSION}.tar.gz")


def test_tag_validation_rejects_malformed_and_mismatched_tags():
    assert validate_tag(f"v{VERSION}", VERSION) == VERSION
    with pytest.raises(ReleaseValidationError, match="not a versioned tag"):
        validate_tag("latest", VERSION)
    with pytest.raises(ReleaseValidationError, match="implies version 0.0.2"):
        validate_tag("v0.0.2", VERSION)


def test_release_notes_must_match_built_version():
    current = (
        "# OBrian\n\n"
        f"uv tool install 'obrian @ {LATEST_TARBALL_URL}'\n\n"
        f"obrian version    # -> {VERSION}\n"
    )
    assert validate_release_notes(current, VERSION) == VERSION

    stale = (
        "# OBrian\n\n"
        "uv tool install 'obrian @ "
        "https://github.com/hieudoanm/obrian/releases/download/v0.0.2/"
        "obrian-0.0.2-py3-none-any.whl'\n\n"
        f"obrian version    # -> {VERSION}\n"
    )
    assert advertised_versions(stale) == {"0.0.2", VERSION}
    with pytest.raises(ReleaseValidationError, match="0.0.2"):
        validate_release_notes(stale, VERSION)


def _write_wheel(path: Path, *, name: str = "obrian", version: str = VERSION) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            f"{name}-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        )


def _write_sdist(path: Path, *, name: str = "obrian", version: str = VERSION) -> None:
    payload = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    with tarfile.open(path, "w:gz") as archive:
        data = payload.encode()
        info = tarfile.TarInfo(f"{name}-{version}/PKG-INFO")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))


def test_dist_dir_validates_names_and_embedded_metadata(tmp_path: Path):
    wheel, sdist = expected_distributions(VERSION)
    _write_wheel(tmp_path / wheel)
    _write_sdist(tmp_path / sdist)

    assert validate_dist_dir(tmp_path, VERSION) == (wheel, sdist)


def test_dist_dir_rejects_mislabelled_metadata(tmp_path: Path):
    wheel, sdist = expected_distributions(VERSION)
    _write_wheel(tmp_path / wheel, version="9.9.9")
    _write_sdist(tmp_path / sdist)

    with pytest.raises(ReleaseValidationError, match="declares version '9.9.9'"):
        validate_dist_dir(tmp_path, VERSION)


def test_cli_validates_tag_notes_and_dist(tmp_path: Path, capsys):
    wheel, sdist = expected_distributions(VERSION)
    _write_wheel(tmp_path / wheel)
    _write_sdist(tmp_path / sdist)
    notes = tmp_path / "RELEASE.md"
    notes.write_text(f"# OBrian\n\nuv tool install 'obrian @ {LATEST_TARBALL_URL}'\n")

    code = main(
        [
            "--version",
            VERSION,
            "--tag",
            f"v{VERSION}",
            "--notes-file",
            str(notes),
            "--dist-dir",
            str(tmp_path),
        ]
    )

    assert code == 0
    assert f"release validation OK: obrian {VERSION}" in capsys.readouterr().out


def test_cli_fails_on_tag_mismatch(capsys):
    code = main(["--version", VERSION, "--tag", "v9.9.9"])

    assert code == 1
    assert "release validation failed" in capsys.readouterr().err
