import pytest

from obrian.core.device import detect_device
from obrian.core.exceptions import DeviceError


def test_auto_resolves_to_available():
    info = detect_device("auto")
    assert info.resolved in info.available
    assert info.available[0] == info.resolved or info.requested == "auto"
    assert info.available


def test_explicit_cpu():
    import importlib.util

    info = detect_device("cpu")
    assert info.resolved == "cpu"
    assert info.requested == "cpu"
    expected = "torch" if importlib.util.find_spec("torch") else "none"
    assert info.backend == expected


def test_unavailable_device_raises():
    with pytest.raises(DeviceError, match="not available"):
        detect_device("tpu")


def test_device_info_shape():
    info = detect_device()
    assert isinstance(info.available, list)
    assert info.backend in ("torch", "none")
