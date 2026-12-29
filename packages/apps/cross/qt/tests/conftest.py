"""Shared fixtures — isolated OBrian home + desktop state per test."""

from __future__ import annotations

import numpy as np
import pytest

from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.sdk import DesktopSDK
from obrian_desktop.core.state import DesktopState
from obrian_desktop.core.workers import TaskManager


@pytest.fixture()
def obrian_home(tmp_path, monkeypatch):
    """Point OBrian's config root at a temp dir so tests never touch real state."""
    home = tmp_path / "obrian"
    monkeypatch.setenv("OBRIAN_HOME", str(home))
    return home


@pytest.fixture()
def state(tmp_path):
    return DesktopState(path=tmp_path / "desktop" / "state.json")


@pytest.fixture()
def tasks(qapp):
    return TaskManager()


@pytest.fixture()
def sdk(tasks):
    return DesktopSDK(tasks)


@pytest.fixture()
def ctx(sdk, state, tasks, qapp):
    return DesktopContext(sdk=sdk, state=state, tasks=tasks, window=None)  # type: ignore[arg-type]


@pytest.fixture()
def npy_recording(tmp_path):
    """A small synthetic .npy + sidecar the SDK can actually load."""
    rng = np.random.default_rng(0)
    data = (1e-6 * rng.standard_normal((4, 512))).astype("float32")
    path = tmp_path / "sample.npy"
    np.save(path, data)
    sidecar = {
        "sampling_rate": 256.0,
        "modality": "eeg",
        "units": "V",
        "channel_names": ["Fp1", "Fp2", "C3", "C4"],
    }
    import json

    path.with_suffix(".npy.json").write_text(json.dumps(sidecar))
    return path
