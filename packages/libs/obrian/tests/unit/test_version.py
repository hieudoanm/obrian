"""Version consistency: pyproject, installed metadata, CLI and API agree."""

import tomllib
from importlib.metadata import version
from pathlib import Path

import obrian

_PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def test_version_matches_pyproject():
    declared = tomllib.loads(_PYPROJECT.read_text())["project"]["version"]
    assert obrian.__version__ == declared


def test_version_matches_installed_metadata():
    assert obrian.__version__ == version("obrian")


def test_cli_and_api_report_same_version():
    from typer.testing import CliRunner

    from obrian.cli.main import app

    out = CliRunner().invoke(app, ["version"]).output
    assert obrian.__version__ in out

    from fastapi.testclient import TestClient

    from obrian.api.app import create_app

    assert (
        TestClient(create_app(runtime=_stub_runtime())).get("/api/version").json()["version"]
        == obrian.__version__
    )


def _stub_runtime():
    import types

    return types.SimpleNamespace()
