"""Live controller — scan wiring, session lifecycle, drain logic."""

from __future__ import annotations

import numpy as np
import pytest

from obrian_desktop.controllers.live import LiveController


class FakeReader:
    def __init__(self):
        self.calls = 0

    def next_window(self, timeout_s=5.0):
        self.calls += 1

        class Rec:
            data = np.zeros((2, 128), dtype=np.float32)
            channel_names = ["A", "B"]
            sampling_rate = 128.0
            metadata = {"lsl_t0": 0.0, "lsl_t1": 1.0, "samples_dropped_this_window": 0}

        return Rec()


class FakeLiveSDK:
    def __init__(self, fail_reader=False, fail_model=False):
        self.fail_reader = fail_reader
        self.fail_model = fail_model

    def scan_lsl_streams(self, timeout=2.5):
        return [
            {
                "name": "TestEEG",
                "type": "EEG",
                "channels": 2,
                "srate": 128.0,
                "source_id": "x",
                "hostname": "h",
            }
        ]

    def list_models(self):
        class M:
            id = "test-model"
            name = "Test Model"

        return [M()]

    def is_installed(self, model_id):
        return True

    def open_lsl_reader(self, name, window_s, step_s):
        if self.fail_reader:
            raise ValueError("no such stream")
        return FakeReader()

    def load(self, model_id):
        if self.fail_model:
            raise ValueError("weights missing")
        return object()

    def encode(self, handle, rec):
        return {"output": np.ones(8, dtype=np.float32)}


@pytest.fixture()
def ctl(ctx, qapp):
    return LiveController(ctx)


def test_scan_populates_streams_and_models(ctx, ctl, qtbot):
    # FakeSDK is wired through the ctx fixture's real DesktopSDK — patch attrs
    ctx.sdk.scan_lsl_streams = FakeLiveSDK().scan_lsl_streams
    ctx.sdk.list_models = FakeLiveSDK().list_models
    ctx.sdk.is_installed = FakeLiveSDK().is_installed
    ctl.scan()
    assert ctl.scanning is True
    qtbot.waitUntil(lambda: not ctl.scanning, timeout=5000)
    assert len(ctl.streamList) == 1
    assert ctl.streamList[0]["name"] == "TestEEG"
    assert len(ctl.modelList) == 1
    assert ctl.modelList[0]["id"] == "test-model"


def test_scan_failure_sets_error(ctx, ctl, qtbot):
    def boom(timeout=2.5):
        raise ImportError("pylsl missing")

    ctx.sdk.scan_lsl_streams = boom
    ctl.scan()
    qtbot.waitUntil(lambda: not ctl.scanning, timeout=5000)
    assert ctl.error != ""
    assert ctl.lslAvailable is False  # pylsl import failure → distinct UI state


def test_start_then_stop_produces_frames(ctx, ctl, qtbot):
    fake = FakeLiveSDK()
    ctx.sdk.open_lsl_reader = fake.open_lsl_reader
    ctx.sdk.load = fake.load
    ctx.sdk.encode = fake.encode
    ctl.start("TestEEG", "test-model", 1.0, 0.5)
    assert ctl.active is True
    qtbot.waitUntil(lambda: ctl.windowIndex >= 3, timeout=5000)
    ctl.stop()
    qtbot.waitUntil(lambda: not ctl.active, timeout=5000)
    assert ctl.windowIndex >= 3
    assert ctl.embeddingDim == 8
    assert ctl.channelNames == ["A", "B"]
    assert len(ctl.signalRows) == 2
    assert ctl.latency.get("n_windows", 0) >= 3
    assert ctl.error == ""


def test_reader_failure_surfaces_error_not_crash(ctx, ctl, qtbot):
    fake = FakeLiveSDK(fail_reader=True)
    ctx.sdk.open_lsl_reader = fake.open_lsl_reader
    ctl.start("Gone", "test-model", 1.0, 0.5)
    qtbot.waitUntil(lambda: not ctl.active, timeout=5000)
    assert "no such stream" in ctl.error
    assert ctl.windowIndex == 0


def test_model_load_failure_surfaces_error(ctx, ctl, qtbot):
    fake = FakeLiveSDK(fail_model=True)
    ctx.sdk.open_lsl_reader = fake.open_lsl_reader
    ctx.sdk.load = fake.load
    ctl.start("TestEEG", "bad-model", 1.0, 0.5)
    qtbot.waitUntil(lambda: not ctl.active, timeout=5000)
    assert "weights missing" in ctl.error


def test_start_guard_no_stream_name(ctx, ctl):
    ctl.start("", "test-model", 1.0, 0.5)
    assert ctl.active is False


def test_double_start_ignored(ctx, ctl, qtbot):
    fake = FakeLiveSDK()
    ctx.sdk.open_lsl_reader = fake.open_lsl_reader
    ctx.sdk.load = fake.load
    ctx.sdk.encode = fake.encode
    ctl.start("TestEEG", "test-model", 1.0, 0.5)
    qtbot.waitUntil(lambda: ctl.windowIndex >= 1, timeout=5000)
    ctl.start("TestEEG", "test-model", 1.0, 0.5)  # second start while active — no-op
    ctl.stop()
    qtbot.waitUntil(lambda: not ctl.active, timeout=5000)


def test_scan_blocked_while_active(ctx, ctl, qtbot):
    fake = FakeLiveSDK()
    ctx.sdk.open_lsl_reader = fake.open_lsl_reader
    ctx.sdk.load = fake.load
    ctx.sdk.encode = fake.encode
    ctl.start("TestEEG", "test-model", 1.0, 0.5)
    qtbot.waitUntil(lambda: ctl.windowIndex >= 1, timeout=5000)
    ctl.scan()  # must no-op while streaming
    assert ctl.scanning is False
    ctl.stop()
    qtbot.waitUntil(lambda: not ctl.active, timeout=5000)


def test_frame_properties_cover_display(ctx, ctl, qtbot):
    fake = FakeLiveSDK()
    ctx.sdk.open_lsl_reader = fake.open_lsl_reader
    ctx.sdk.load = fake.load
    ctx.sdk.encode = fake.encode
    ctl.start("TestEEG", "test-model", 1.0, 0.5)
    qtbot.waitUntil(lambda: ctl.windowIndex >= 1, timeout=5000)
    assert len(ctl.embeddingPreview) == 8
    assert ctl.sfreq == 128.0
    assert ctl.droppedSamples == 0
    assert ctl.streamName == "TestEEG"
    assert ctl.modelId == "test-model"
    ctl.stop()
    qtbot.waitUntil(lambda: not ctl.active, timeout=5000)


def test_encode_failure_inside_worker(ctx, ctl, qtbot):
    fake = FakeLiveSDK()
    ctx.sdk.open_lsl_reader = fake.open_lsl_reader
    ctx.sdk.load = fake.load

    def boom(handle, rec):
        raise RuntimeError("encode blew up")

    ctx.sdk.encode = boom
    ctl.start("TestEEG", "test-model", 1.0, 0.5)
    qtbot.waitUntil(lambda: not ctl.active, timeout=5000)
    assert "encode blew up" in ctl.error
    assert ctl.windowIndex == 0  # no frame ever rendered
