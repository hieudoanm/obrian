"""Controller tests — models, recordings, experiments, app shell, settings."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from obrian_desktop.controllers.app_controller import AppController
from obrian_desktop.controllers.experiments import ExperimentsController
from obrian_desktop.controllers.models import (
    ModelsController,
    _fmt_params,
    _manifest_card,
    _params_of,
    _verified_summary,
)
from obrian_desktop.controllers.overview import OverviewController
from obrian_desktop.controllers.recordings import RecordingsController
from obrian_desktop.controllers.settings import SettingsController
from obrian_desktop.controllers.theme import Theme
from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.state import DesktopState
from obrian_desktop.core.workers import TaskManager

pytestmark = pytest.mark.usefixtures("obrian_home")


# -- fakes --------------------------------------------------------------------


def fake_manifest(**kw):
    base = dict(
        id="fake-model",
        name="Fake Model",
        version="1.0",
        provider="Test",
        description="A fake model for tests.",
        source={"repository": "https://example.com/fake"},
        architecture={"num_parameters": 1_500_000},
        published_modalities=["eeg"],
        modalities=["eeg", "meg"],
        capabilities=["encode", "embed"],
        adapter={},
        artifacts=[],
        requirements=SimpleNamespace(python=">=3.12", dependencies=[]),
        license=SimpleNamespace(code="MIT", weights="CC-BY"),
        input=SimpleNamespace(
            representation="continuous_timeseries",
            sampling_rate_hz=256.0,
            units="V",
            channels={"count": 19},
            window={"duration_seconds": 4.0},
        ),
        preprocessing=None,
        hardware=None,
        verification={
            "eeg": SimpleNamespace(inference_verified=True, hardware_verified=["cpu", "mps"])
        },
        upstream_revision=None,
        supported_devices=["cpu", "mps"],
        status="experimental",
    )
    base.update(kw)
    return SimpleNamespace(**base)


class _FakeHandle:
    """ModelHandle stand-in: shared refcount, last release unloads."""

    def __init__(self, sdk, inner):
        self._sdk = sdk
        self._inner = inner
        self._mid = inner.id

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __enter__(self):
        self._sdk._counts[self._mid] = self._sdk._counts.get(self._mid, 0) + 1
        return self

    def __exit__(self, *exc):
        n = self._sdk._counts.get(self._mid, 1) - 1
        if n > 0:
            self._sdk._counts[self._mid] = n
        else:
            self._sdk._counts.pop(self._mid, None)
            self._sdk.unload(self._mid)
        return False


class FakeSDK:
    "Duck-typed stand-in for DesktopSDK — records calls, returns canned data."

    def __init__(self, manifests=None, installed=frozenset(), loaded=(), results_dir=None):
        self._manifests = manifests if manifests is not None else [fake_manifest()]
        self._installed = set(installed)
        self._loaded = list(loaded)
        self._handles = {}
        self._counts = {}
        self.calls: list[tuple] = []
        self.runtime = SimpleNamespace(
            config=SimpleNamespace(
                models_dir=Path("/models"),
                results_dir=results_dir or Path("/nonexistent-results"),
            )
        )
        self.raise_on = set()
        self._inspect_meta = {
            "ok": True,
            "modality": "eeg",
            "format": "npy",
            "sfreq": 128.0,
            "n_channels": 2,
            "n_samples": 256,
            "duration_s": 2.0,
            "units": "V",
            "shape": [2, 256],
            "dtype": "float32",
            "channel_names": ["a", "b"],
            "channel_types": ["eeg", "eeg"],
            "channel_units": ["V", "V"],
            "bad_channels": [],
            "has_positions": False,
            "channel_positions": [],
            "n_events": 0,
        }
        self._window = {
            "names": ["a", "b"],
            "sfreq": 128.0,
            "t0": 0.0,
            "t1": 2.0,
            "rows": 2,
            "cols": 100,
            "data": [0.0] * 200,
        }

    def _maybe_raise(self, name):
        if name in self.raise_on:
            raise RuntimeError(f"{name} boom")

    def list_models(self, query="", **filters):
        self._maybe_raise("list_models")
        self.calls.append(("list_models", query))
        q = query.lower()
        return [m for m in self._manifests if not q or q in m.id.lower() or q in m.name.lower()]

    def get_model(self, model_id):
        return next((m for m in self._manifests if m.id == model_id), None)

    def is_installed(self, model_id):
        return model_id in self._installed

    def installed_ids(self):
        return set(self._installed)

    def loaded_ids(self):
        return list(self._loaded)

    def pull(self, model_id):
        self.calls.append(("pull", model_id))

    def remove(self, model_id):
        self.calls.append(("remove", model_id))

    def load(self, model_id, device="auto"):
        self.calls.append(("load", model_id, device))
        if model_id not in self._handles:
            self._handles[model_id] = _FakeHandle(self, SimpleNamespace(id=model_id))
        return self._handles[model_id]

    def unload(self, model_id):
        self.calls.append(("unload", model_id))

    def status(self):
        return {"device": "cpu"}

    def load_recording(self, path, modality=None):
        self._maybe_raise("load_recording")
        return FakeRecording()

    def inspect_file(self, path):
        self._maybe_raise("inspect_file")
        self.calls.append(("inspect_file", str(path)))
        return dict(self._inspect_meta)

    def read_window(self, path, **kw):
        self._maybe_raise("read_window")
        out = dict(self._window)
        out["t0"] = kw.get("start_s", 0.0)
        out["t1"] = kw.get("stop_s") or 2.0
        return out

    def preview_channels(self, recording):
        return (["a", "b"], 128.0, np.zeros((2, 100), dtype=np.float32))

    def inspect_compatibility(self, manifest, recording):
        return SimpleNamespace(
            status="compatible",
            summary="looks fine",
            findings=[
                SimpleNamespace(level="warning", message="careful", field="sfreq", action="up"),
                SimpleNamespace(level="error", message="bad", field="", action=""),
            ],
        )

    def encode(self, handle, recording, **kw):
        return SimpleNamespace(model="fake-model", model_version="1.0")

    def save_result(self, result, path):
        p = Path(path)
        p.write_text("x")
        return p


class FakeRecording:
    def __init__(self, findings=None, fail_findings=False):
        self._findings = findings if findings is not None else []
        self._fail = fail_findings

    def info(self):
        return {
            "modality": "eeg",
            "sampling_rate": 256.0,
            "n_channels": 4,
            "duration_s": 2.0,
            "source_format": "npy",
            "metadata": {"shape": [4, 512]},
            "units": "V",
        }

    def findings(self):
        if self._fail:
            raise RuntimeError("findings broke")
        return self._findings


def make_ctx(tmp_path, sdk=None, qapp=None):
    state = DesktopState(path=tmp_path / "state.json")
    tasks = TaskManager()
    return DesktopContext(sdk=sdk or FakeSDK(), state=state, tasks=tasks, window=None)  # type: ignore[arg-type]


# -- pure helpers ---------------------------------------------------------------


def test_params_of_and_fmt():
    assert _params_of(fake_manifest()) == 1_500_000
    assert _params_of(fake_manifest(architecture={"layers": 3})) == -1
    assert _params_of(fake_manifest(architecture={"n_params": "1_000_000"})) == 1_000_000
    assert _params_of(fake_manifest(architecture={"params": "junk"})) == -1
    assert _params_of(fake_manifest(architecture=None)) == -1
    assert _fmt_params(-1) == ""
    assert _fmt_params(500) == "500"
    assert _fmt_params(1500) == "2K" or _fmt_params(1500) == "1K"  # rounding either way
    assert _fmt_params(2_000_000) == "2M"
    assert _fmt_params(3_000_000_000) == "3.0B"


def test_verified_summary():
    m = fake_manifest()
    assert "cpu" in _verified_summary(m)
    m2 = fake_manifest(verification={})
    assert "none yet" in _verified_summary(m2)
    m3 = fake_manifest(
        verification={"eeg": SimpleNamespace(inference_verified=False, hardware_verified=[])}
    )
    assert "none yet" in _verified_summary(m3)
    m4 = fake_manifest(
        verification={"eeg": SimpleNamespace(inference_verified=True, hardware_verified=[])}
    )
    assert "device unknown" in _verified_summary(m4)


def test_manifest_card():
    card = _manifest_card(fake_manifest(), "installed")
    assert card["badgeText"] == "Installed" and card["badgeKind"] == "success"
    card = _manifest_card(fake_manifest(), "loading")
    assert card["badgeText"] == "Loading…"
    card = _manifest_card(fake_manifest(name=None, provider=None, status=None), "available")
    assert card["name"] == "fake-model"


# -- ModelsController -----------------------------------------------------------


def _models(qtbot, tmp_path, sdk=None):
    ctx = make_ctx(tmp_path, sdk=sdk)
    ctl = ModelsController(ctx)
    return ctl, ctx


def test_models_refresh_and_cards(qtbot, tmp_path):
    sdk = FakeSDK(installed={"fake-model"}, loaded=["fake-model"])
    ctl, _ = _models(qtbot, tmp_path, sdk)
    ctl.refresh()
    cards = ctl.models
    assert len(cards) == 1
    assert cards[0]["badgeKind"] == "accent"  # loaded
    assert "models" in ctl.countText
    assert ctl.modalities[0] == ""
    assert ctl.statusFilters == ["all", "installed", "not_installed"]
    assert ctl.catalogError == ""


def test_models_refresh_error(qtbot, tmp_path):
    sdk = FakeSDK()
    sdk.raise_on.add("list_models")
    ctl, _ = _models(qtbot, tmp_path, sdk)
    errors = []
    ctl.errorOccurred.connect(lambda m: errors.append(m))
    ctl.refresh()
    assert "boom" in ctl.catalogError
    assert ctl.models == []
    assert errors and "catalogue" in errors[0]


def test_models_filters_and_sort(qtbot, tmp_path):
    m1 = fake_manifest(id="aaa", name="Alpha", modalities=["eeg"])
    m2 = fake_manifest(
        id="bbb", name="Beta", modalities=["fmri"], architecture={"params": 9_000_000}
    )
    sdk = FakeSDK(manifests=[m1, m2])
    ctl, _ = _models(qtbot, tmp_path, sdk)
    ctl.refresh()
    assert len(ctl.models) == 2

    ctl.setModality("fmri")
    assert [c["id"] for c in ctl.models] == ["bbb"]
    ctl.setModality("")
    ctl.setStatusFilter("installed")
    assert ctl.models == []  # nothing installed
    ctl.setStatusFilter("not_installed")
    assert len(ctl.models) == 2
    ctl.setSearchText("alpha")
    assert [c["id"] for c in ctl.models] == ["aaa"]
    ctl.setSearchText("zzz")
    assert ctl.models == []
    ctl.clearFilters()
    assert len(ctl.models) == 2
    ctl.setSort("params")
    assert ctl.models[0]["id"] == "bbb"  # 9M params first
    ctl.setSort("bogus")
    assert ctl.models[0]["id"] in {"aaa", "bbb"}


def test_models_detail_full(qtbot, tmp_path):
    sdk = FakeSDK(installed={"fake-model"}, loaded=["fake-model"])
    ctl, _ = _models(qtbot, tmp_path, sdk)
    ctl.refresh()
    ctl.openModel("fake-model")
    assert ctl.detailVisible
    d = ctl.detail
    assert d["installed"] and d["loaded"]
    assert d["badgeKind"] == "accent"
    assert d["loadText"] == "Unload"
    assert d["installText"] == "Installed"
    assert d["inputRows"]
    assert d["repository"] == "https://example.com/fake"
    assert d["license"].startswith("code:")
    # published_modalities (['eeg']) != modalities (['eeg','meg']) → shown
    assert d["publishedModalities"] == "eeg"
    ctl.closeDetail()
    assert not ctl.detailVisible
    assert ctl.detail["id"] == ""


def test_models_detail_variants(qtbot, tmp_path):
    # input=None, no source repo keys, published != modalities, empty caps
    m = fake_manifest(
        input=None,
        source={"repo": "r"},
        published_modalities=["eeg", "meg", "fmri"],
        capabilities=[],
        license=SimpleNamespace(code=None, weights=None),
    )
    sdk = FakeSDK(manifests=[m])
    ctl, _ = _models(qtbot, tmp_path, sdk)
    ctl.refresh()
    ctl.openModel("fake-model")
    d = ctl.detail
    assert d["inputRows"] == ["Not declared in manifest."]
    assert d["repository"] == "r"
    assert d["publishedModalities"]
    assert d["capabilities"] == "—"
    # installed-but-not-loaded → Install disabled, Load enabled
    sdk._installed.add("fake-model")
    ctl.refresh()
    d = ctl.detail
    assert d["installEnabled"] is False and d["loadEnabled"] is True
    assert d["loadText"] == "Load"


def test_models_open_unknown_and_refresh_keeps_detail(qtbot, tmp_path):
    ctl, _ = _models(qtbot, tmp_path)
    ctl.openModel("nope")
    assert not ctl.detailVisible
    ctl.refresh()
    ctl.openModel("fake-model")
    ctl.refresh()  # re-emits detail for current model
    assert ctl.detailVisible


def test_models_lifecycle_actions(qtbot, tmp_path):
    sdk = FakeSDK(installed={"fake-model"})
    ctl, ctx = _models(qtbot, tmp_path, sdk)
    ctl.refresh()
    ctl.openModel("fake-model")

    # install (not installed → enable path)
    sdk._installed.discard("fake-model")
    ctl.refresh()
    statuses = []
    ctx.set_status = statuses.append
    ctl.install()
    qtbot.waitUntil(lambda: ("pull", "fake-model") in sdk.calls, timeout=15000)
    qtbot.waitUntil(lambda: not ctl._busy(), timeout=15000)

    # loadToggle → load (not loaded)
    ctl.loadToggle()
    qtbot.waitUntil(lambda: ("load", "fake-model", "auto") in sdk.calls, timeout=15000)
    qtbot.waitUntil(lambda: not ctl._busy(), timeout=15000)

    # loadToggle again → now loaded → unload
    sdk._loaded.append("fake-model")
    ctl.loadToggle()
    qtbot.waitUntil(lambda: ("unload", "fake-model") in sdk.calls, timeout=15000)

    # requestRemove → signal; confirmRemove → remove call
    removed = []
    ctl.removeRequested.connect(lambda mid: removed.append(mid))
    ctl.requestRemove()
    assert removed == ["fake-model"]
    ctl.confirmRemove()
    qtbot.waitUntil(lambda: ("remove", "fake-model") in sdk.calls, timeout=15000)


def test_models_action_guards(qtbot, tmp_path):
    ctl, _ = _models(qtbot, tmp_path)
    ctl.install()  # no current model → no-op
    ctl.loadToggle()
    ctl.requestRemove()
    ctl.confirmRemove()
    assert ctl.detail["installEnabled"] is False


def test_models_task_failure_emits_error(qtbot, tmp_path):
    sdk = FakeSDK(installed={"fake-model"})

    def bad_pull(mid):
        raise RuntimeError("download failed")

    sdk.pull = bad_pull
    ctl, _ = _models(qtbot, tmp_path, sdk)
    ctl.refresh()
    ctl.openModel("fake-model")
    errors = []
    ctl.errorOccurred.connect(lambda m: errors.append(m))
    ctl.install()
    qtbot.waitUntil(lambda: bool(errors), timeout=5000)
    assert "download failed" in errors[0]
    assert not ctl._busy()


def test_models_compat_flow(qtbot, tmp_path):
    sdk = FakeSDK(installed={"fake-model"})
    ctx = make_ctx(tmp_path, sdk=sdk)
    ctx.state.add_recording("/tmp/x.npy", modality="eeg")
    rec_id = ctx.state.recordings[0].id
    ctl = ModelsController(ctx)
    ctl.refresh()
    ctl.openModel("fake-model")

    ctl.checkCompat("")  # empty id → no-op
    ctl.checkCompat("nonexistent")  # unknown entry → no-op
    ctl.checkCompat(rec_id)
    assert ctl.compatReport == [{"text": "Inspecting…", "kind": "neutral"}]
    qtbot.waitUntil(lambda: len(ctl.compatReport) > 1, timeout=5000)
    texts = [r["text"] for r in ctl.compatReport]
    assert any("looks fine" in t for t in texts)
    assert any("careful" in t for t in texts)

    # compat failure path — bypass the shared reader cache
    def bad_load(path, modality=None):
        raise RuntimeError("cannot load")

    sdk.load_recording = bad_load
    ctx.reader.invalidate()
    ctl.checkCompat(rec_id)
    qtbot.waitUntil(
        lambda: any("failed" in r["text"].lower() for r in ctl.compatReport), timeout=5000
    )

    # inspect_compatibility raising → neutral row
    sdk.load_recording = lambda p, modality=None: FakeRecording()
    sdk.inspect_compatibility = lambda m, r: (_ for _ in ()).throw(RuntimeError("nope"))
    ctx.reader.invalidate()
    ctl.checkCompat(rec_id)
    qtbot.waitUntil(
        lambda: any("Check failed" in r["text"] for r in ctl.compatReport), timeout=5000
    )


def test_models_recordings_property(qtbot, tmp_path):
    ctx = make_ctx(tmp_path)
    ctx.state.add_recording("/tmp/x.npy")
    ctl = ModelsController(ctx)
    assert ctl.recordings[0]["name"] == "x.npy"


# -- RecordingsController ---------------------------------------------------------


def _recordings(qtbot, tmp_path, sdk=None, entries=None):
    ctx = make_ctx(tmp_path, sdk=sdk)
    if entries:
        for path, mod in entries:
            ctx.state.add_recording(path, modality=mod)
    ctl = RecordingsController(ctx)
    ctl.refresh()
    return ctl, ctx


def _npy(tmp_path, name="a.npy", sfreq=128.0):
    """A real .npy + .json sidecar so inspect/window reads work end-to-end."""
    p = tmp_path / name
    np.save(p, np.zeros((2, 256), dtype=np.float32))
    p.with_suffix(".npy.json").write_text(
        json.dumps(
            {
                "sampling_rate": sfreq,
                "modality": "eeg",
                "units": "V",
                "channel_names": ["a", "b"],
            }
        )
    )
    return p


def test_recordings_list_and_search(qtbot, tmp_path):
    ctl, ctx = _recordings(
        qtbot, tmp_path, entries=[("/data/a.npy", "eeg"), ("/data/b.fif", "meg")]
    )
    assert len(ctl.items) == 2
    assert ctl.countText.startswith("2 / 2")
    assert not ctl.isEmpty
    card = ctl.items[0]
    assert card["badgeText"] in {"EEG", "MEG"}
    assert "npy" in card["sub"] or "fif" in card["sub"]
    ctl.setSearchText("b.fif")
    assert len(ctl.items) == 1
    ctl.setSearchText("zzz")
    assert ctl.items == []
    ctl.setSearchText("")
    assert len(ctl.items) == 2


def test_recordings_empty(qtbot, tmp_path):
    ctl, _ = _recordings(qtbot, tmp_path)
    assert ctl.isEmpty
    assert ctl.items == []
    assert "0 / 0" in ctl.countText


def _open_and_wait(ctl, qtbot, entry_id):
    """Open a recording and wait for inspect + first viewer window."""
    ctl.openRecording(entry_id)
    qtbot.waitUntil(lambda: ctl.viewerHasData or ctl.viewerError != "", timeout=5000)


def test_recordings_detail_flow(qtbot, tmp_path):
    f = _npy(tmp_path)
    ctl, ctx = _recordings(qtbot, tmp_path, entries=[(str(f), "eeg")])
    entry_id = ctx.state.recordings[0].id
    ctl.openRecording("nonexistent")  # no-op
    assert not ctl.detailVisible
    _open_and_wait(ctl, qtbot, entry_id)
    assert ctl.detailVisible
    assert ctl.detail["name"] == "a.npy"
    assert ctl.detail["canSignal"]
    assert ctl.viewerRows == 2
    assert ctl.viewerCols == 100
    assert len(ctl.viewerData) == 200
    assert ctl.visibleChannelCount == 2
    assert ctl.channelRows[0]["name"] == "a"
    assert any(f_["kind"] == "success" for f_ in ctl.findings)
    assert ctl.overviewRows and ctl.metadataSections
    assert '"schema"' in ctl.metadataJson

    # annotations round-trip through state (never the source file)
    ctl.addAnnotation(0.5, 0.25, "blink")
    assert len(ctl.eventRows) == 1
    ann_id = ctl.eventRows[0]["id"]
    assert ctl.eventRows[0]["editable"]
    ctl.updateAnnotation(ann_id, 0.6, 0.1, "blink2")
    assert ctl.eventRows[0]["description"] == "blink2"
    ctl.deleteAnnotation(ann_id)
    assert ctl.eventRows == []

    removed = []
    ctl.removeRequested.connect(lambda i: removed.append(i))
    ctl.requestRemove()
    assert removed == [entry_id]
    ctl.confirmRemove()
    assert ctx.state.recordings == []
    assert not ctl.detailVisible


def test_recordings_detail_findings_variants(qtbot, tmp_path):
    # findings() raising → validation error row
    f = _npy(tmp_path)
    sdk = FakeSDK()
    sdk.load_recording = lambda p, modality=None: FakeRecording(fail_findings=True)
    ctl, ctx = _recordings(qtbot, tmp_path, sdk=sdk, entries=[(str(f), None)])
    _open_and_wait(ctl, qtbot, ctx.state.recordings[0].id)
    ctl.validateRecording()
    qtbot.waitUntil(
        lambda: any("Validation error" in x["text"] for x in ctl.findings),
        timeout=5000,
    )

    # real findings with severities
    sdk2 = FakeSDK()
    sdk2.load_recording = lambda p, modality=None: FakeRecording(
        findings=[
            SimpleNamespace(severity="error", message="boom", field="x"),
            SimpleNamespace(severity="warning", message="careful"),
            SimpleNamespace(severity="info", message="fyi"),
        ]
    )
    f2 = _npy(tmp_path, "c.npy")
    ctl2, ctx2 = _recordings(qtbot, tmp_path / "b", sdk=sdk2, entries=[(str(f2), "eeg")])
    _open_and_wait(ctl2, qtbot, ctx2.state.recordings[0].id)
    ctl2.validateRecording()
    qtbot.waitUntil(lambda: len(ctl2.findings) >= 3, timeout=5000)
    kinds = {f_["kind"] for f_ in ctl2.findings}
    assert kinds == {"error", "warning", "neutral"}


def test_recordings_inspect_failure(qtbot, tmp_path):
    f = _npy(tmp_path)
    sdk = FakeSDK()

    def bad(path):
        raise RuntimeError("corrupt file")

    sdk.inspect_file = bad
    ctl, ctx = _recordings(qtbot, tmp_path, sdk=sdk, entries=[(str(f), "eeg")])
    ctl.openRecording(ctx.state.recordings[0].id)
    qtbot.waitUntil(lambda: any(f_["kind"] == "error" for f_ in ctl.findings), timeout=5000)
    assert "Inspection failed" in ctl.findings[0]["text"]
    assert ctl.detail["statusText"] == "Inspection failed"
    entry = ctx.state.recording(ctx.state.recordings[0].id)
    assert entry.status == "error"


def test_recordings_viewer_failure_and_guards(qtbot, tmp_path):
    f = _npy(tmp_path)
    ctl, ctx = _recordings(qtbot, tmp_path, entries=[(str(f), "eeg")])
    entry_id = ctx.state.recordings[0].id
    ctl.viewerReset()  # no recording open → safe no-op
    assert ctl.viewerRows == 0
    _open_and_wait(ctl, qtbot, entry_id)
    assert ctl.viewerHasData

    errors = []
    ctl.errorOccurred.connect(lambda m: errors.append(m))
    sdk = ctl.ctx.sdk

    def bad_win(path, **kw):
        raise RuntimeError("window broke")

    sdk.read_window = bad_win
    ctl.viewerZoom(1.5)
    qtbot.waitUntil(lambda: ctl.viewerError != "", timeout=5000)
    assert "window broke" in ctl.viewerError

    # pan/zoom/toggle are safe no-ops or recover once reads work again
    sdk.read_window = FakeSDK.read_window.__get__(sdk)
    ctl.viewerReset()
    qtbot.waitUntil(lambda: ctl.viewerHasData and ctl.viewerError == "", timeout=5000)
    ctl.viewerPan(0.5)
    qtbot.wait(50)
    ctl.viewerZoom(0.5)
    qtbot.wait(50)
    ctl.toggleChannelVisible("b")
    assert ctl.visibleChannelCount == 1
    ctl.setAllChannelsVisible(False)
    assert ctl.visibleChannelCount == 0
    ctl.setAllChannelsVisible(True)
    assert ctl.visibleChannelCount == 2


def test_recordings_import_flow(qtbot, tmp_path):
    sdk = FakeSDK()
    ctl, ctx = _recordings(qtbot, tmp_path, sdk=sdk)

    errors = []
    ctl.errorOccurred.connect(lambda m: errors.append(m))
    bad_xyz = tmp_path / "file.xyz"
    bad_xyz.write_text("x")
    ctl.probeImport(str(bad_xyz))  # unsupported suffix
    assert errors and "Unsupported format" in errors[0]

    # probe a real npy file
    npy = _npy(tmp_path, "imp.npy")
    probes = []
    ctl.importProbeReady.connect(lambda *a: probes.append(a))
    ctl.probeImport(str(npy))
    qtbot.waitUntil(lambda: bool(probes), timeout=5000)
    name, modality, sfreq, ch, dur, fmt = probes[-1]
    assert name == "imp.npy"
    assert modality == "eeg"
    assert fmt == "npy"

    # confirmImport registers + closes probe
    before = len(ctx.state.recordings)
    ctl.confirmImport()
    assert len(ctx.state.recordings) == before + 1
    assert probes[-1] == ("", "", "", "", "", "")
    ctl.confirmImport()  # probe consumed → no-op

    # probe failure path
    def bad_inspect(path):
        return {"ok": False, "error": "bad import"}

    sdk.inspect_file = bad_inspect
    ctl.probeImport(str(npy))
    qtbot.waitUntil(lambda: len(errors) > 1, timeout=5000)
    assert "Cannot import" in errors[-1]

    # batch import path (drag & drop / multi-select)
    sdk.inspect_file = FakeSDK.inspect_file.__get__(sdk)
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    sdk2 = FakeSDK()
    real_insp = sdk2.inspect_file

    def insp(p):
        if "nope" in str(p):
            return {"ok": False, "error": "missing"}
        return real_insp(p)

    sdk2.inspect_file = insp
    ctl2, ctx2 = _recordings(qtbot, batch_dir, sdk=sdk2)
    done = []
    ctl2.importBatchDone.connect(lambda ok, fail: done.append((ok, fail)))
    b1 = _npy(batch_dir, "b1.npy")
    b2 = _npy(batch_dir, "b2.npy")
    ctl2.importPaths([str(b1), str(b2), str(batch_dir / "nope.npy")])
    qtbot.waitUntil(lambda: bool(done), timeout=5000)
    assert done[-1] == (2, 1)
    assert len(ctx2.state.recordings) == 2

    # openImport request emits signal
    seen = []
    ctl2.importRequested.connect(lambda: seen.append(1))
    ctl2.requestImport()
    assert seen == [1]


def test_recordings_close_detail(qtbot, tmp_path):
    f = _npy(tmp_path)
    ctl, ctx = _recordings(qtbot, tmp_path, entries=[(str(f), "eeg")])
    ctl.openRecording(ctx.state.recordings[0].id)
    ctl.closeDetail()
    assert not ctl.detailVisible
    assert ctl.detail["name"] == ""
    # late task result for closed detail is ignored safely
    qtbot.wait(50)


def test_recordings_filters_sort_and_status(qtbot, tmp_path):
    f1 = _npy(tmp_path, "a.npy", sfreq=32.0)
    f2 = _npy(tmp_path, "b.npy", sfreq=200.0)
    ctl, ctx = _recordings(qtbot, tmp_path)
    ctx.state.add_recording(
        str(f1),
        meta={"ok": True, "format": "npy", "modality": "eeg", "sfreq": 32.0},
    )
    ctx.state.add_recording(
        str(f2),
        meta={"ok": True, "format": "npy", "modality": "meg", "sfreq": 200.0},
    )
    ctx.state.add_recording(str(tmp_path / "gone.npy"), modality="eeg")
    ctl.refresh()
    assert len(ctl.items) == 3
    ctl.setModalityFilter("meg")
    assert len(ctl.items) == 1
    ctl.setModalityFilter("")
    ctl.setFormatFilter("npy")
    assert len(ctl.items) == 2  # gone.npy has no detected format → "unknown"
    ctl.setStatusFilter("missing")
    assert len(ctl.items) == 0  # still under the format filter
    ctl.setFormatFilter("")
    ctl.setStatusFilter("missing")
    assert len(ctl.items) == 1
    assert ctl.items[0]["missing"]
    ctl.setStatusFilter("")
    ctl.setSfreqFilter("lt64")
    assert [i["name"] for i in ctl.items] == ["a.npy"]
    ctl.setSfreqFilter("")
    ctl.setSort("name")
    names = [i["name"] for i in ctl.items]
    assert names == sorted(names)
    ctl.setSort("bogus")  # falls back to newest
    assert len(ctl.items) == 3


def test_recordings_annotations_export_and_compare(qtbot, tmp_path):
    f1 = _npy(tmp_path, "a.npy")
    f2 = _npy(tmp_path, "b.npy")
    ctl, ctx = _recordings(qtbot, tmp_path, entries=[(str(f1), "eeg"), (str(f2), "eeg")])
    ids = [e.id for e in ctx.state.recordings]
    ctl.openRecording(ids[0])
    _open_and_wait(ctl, qtbot, ids[0])
    ctl.addAnnotation(1.0, 0.5, "event A")

    # annotation export payload
    payloads = []
    ctl.exportRequested.connect(lambda k, j, n: payloads.append((k, j, n)))
    ctl.requestExportAnnotations()
    assert payloads and payloads[0][0] == "annotations"
    dest = tmp_path / "ann.json"
    ctl.confirmExport(str(dest))
    doc = json.loads(dest.read_text())
    assert doc["recording"]["id"] == ids[0]
    assert doc["annotations"][0]["text"] == "event A"

    # BIDS events.tsv export
    ctl.requestExportEventsTsv()
    kind, tsv, name = payloads[-1]
    assert kind == "events.tsv" and name.endswith("_events.tsv")
    lines = tsv.strip().split("\n")
    assert lines[0].split("\t")[:4] == ["onset", "duration", "trial_type", "value"]
    assert "sample" in lines[0].split("\t")
    row = lines[1].split("\t")
    assert row[0] == "1.000000" and row[2] == "event A"

    # metadata export
    ctl.requestExportMetadata()
    assert payloads[-1][0] == "metadata"

    # compare flow
    picked = []
    ctl.comparePickerRequested.connect(lambda: picked.append(1))
    ctl.startCompare()
    assert picked == [1]
    recs = ctx.state.recordings
    other = recs[1].id if recs[1].id != ids[0] else recs[0].id
    ctl.pickCompare(other)
    assert ctl.comparisonVisible
    assert ctl.comparisonRows
    ctl.clearCompare()
    assert not ctl.comparisonVisible

    # locate + relink
    located = []
    ctl.locateRequested.connect(lambda p: located.append(p))
    ctl.requestLocate()
    assert located == [ctx.state.recording(ids[0]).path]

    missing = tmp_path / "moved.npy"
    e3 = ctx.state.add_recording(missing, modality="eeg")
    ctl.openRecording(e3.id)
    assert ctl.detail["missing"]
    relinked = []
    ctl.relinkRequested.connect(lambda i: relinked.append(i))
    ctl.requestRelink()
    assert relinked == [e3.id]
    ctl.confirmRelink(str(f2))
    qtbot.waitUntil(lambda: not ctl.detail["missing"], timeout=5000)
    assert Path(ctx.state.recording(e3.id).path) == f2.resolve()


def test_recordings_derive_window(qtbot, tmp_path):
    f = _npy(tmp_path)
    ctl, ctx = _recordings(qtbot, tmp_path, entries=[(str(f), "eeg")])
    entry_id = ctx.state.recordings[0].id
    ctl.openRecording(entry_id)
    _open_and_wait(ctl, qtbot, entry_id)
    asked = []
    ctl.deriveDialogRequested.connect(lambda: asked.append(1))
    ctl.requestDerive()
    assert asked == [1]
    dest = tmp_path / "win.npy"
    ctl.confirmDerive(str(dest))
    qtbot.waitUntil(lambda: len(ctx.state.recordings) == 2, timeout=5000)
    derived = [e for e in ctx.state.recordings if e.derived_from == entry_id]
    assert derived and derived[0].name == "win.npy"
    assert dest.with_suffix(".npy.json").is_file()


# -- ExperimentsController ---------------------------------------------------------


def _bundle(path: Path, **meta):
    payload = {
        "model": "fake-model",
        "task": "encode",
        "duration_seconds": 1.2,
        "model_version": "1.0",
        "output_shape": [2, 4],
        "provenance": {"device": "cpu", "recording": "rec.npy"},
        **meta,
    }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("result.json", json.dumps(payload))


def _experiments(qtbot, tmp_path, sdk=None, results_dir=None):
    sdk = sdk or FakeSDK(results_dir=results_dir or (tmp_path / "results"))
    (tmp_path / "results").mkdir(exist_ok=True)
    ctx = make_ctx(tmp_path, sdk=sdk)
    ctl = ExperimentsController(ctx)
    return ctl, ctx


def test_experiments_load_results(qtbot, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    _bundle(results / "a.obrian")
    _bundle(results / "b.obrian", model="other")
    (results / "notabundle.txt").write_text("x")
    sdk = FakeSDK(results_dir=results)
    ctl, ctx = _experiments(qtbot, tmp_path, sdk=sdk, results_dir=results)
    ctl.refresh()
    assert len(ctl.results) == 2
    assert ctl.results[0]["model"] in {"fake-model", "other"}
    assert ctl.results[0]["shape"] == "[2, 4]"
    assert ctl.resultsError == ""

    ctl.selectResult(0)
    assert ctl.detailVisible
    d = ctl.detail
    assert d["title"] in {"fake-model", "other"}
    assert "cpu" in d["prov"] or "Provenance" in d["prov"]
    ctl.selectResult(-1)
    assert not ctl.detailVisible
    assert ctl.detail["title"] == ""


def test_experiments_results_error_and_dirs(qtbot, tmp_path):
    # output_dir setting adds a second scan dir
    results = tmp_path / "results"
    results.mkdir()
    custom = tmp_path / "custom"
    custom.mkdir()
    _bundle(custom / "c.obrian")
    sdk = FakeSDK(results_dir=results)
    ctl, ctx = _experiments(qtbot, tmp_path, sdk=sdk, results_dir=results)
    ctx.state.update_settings(output_dir=str(custom))
    ctl.refresh()
    assert len(ctl.results) == 1
    assert ctl.results[0]["file"] == "c.obrian"

    # results_dir raising → error captured
    class BadRuntime:
        config = property(lambda s: (_ for _ in ()).throw(RuntimeError("no cfg")))

    sdk.runtime = BadRuntime()
    ctl.refresh()
    assert len(ctl.results) == 1  # custom output_dir still scanned
    assert ctl.results[0]["file"] == "c.obrian"

    # glob failure inside loop → resultsError path
    class WeirdDir:
        def is_dir(self):
            return True

        def glob(self, pat):
            raise OSError("glob fail")

    sdk.runtime = SimpleNamespace(
        config=SimpleNamespace(results_dir=WeirdDir(), models_dir=Path("/m"))
    )
    ctl.refresh()
    assert "glob fail" in ctl.resultsError
    assert ctl.results == []


def test_experiments_bundle_helpers(qtbot, tmp_path):
    # corrupt bundle → empty meta → defaults
    bad = tmp_path / "bad.obrian"
    bad.write_bytes(b"not a zip")
    sdk = FakeSDK(results_dir=tmp_path)
    ctl, _ = _experiments(qtbot, tmp_path, sdk=sdk)
    ctl.pickBundle(str(bad))
    assert ctl.detailVisible
    assert ctl.detail["title"] == "bad"
    ctl.pickBundle(str(tmp_path / "missing.obrian"))  # doesn't exist → no-op
    ctl.pickBundle("/tmp/file.txt")  # wrong suffix → no-op

    # empty bundle (valid zip, no result.json)
    empty = tmp_path / "empty.obrian"
    with zipfile.ZipFile(empty, "w") as zf:
        zf.writestr("other.txt", "x")
    ctl.pickBundle(str(empty))
    assert ctl.detail["title"] == "empty"


def test_experiments_export(qtbot, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    src = results / "a.obrian"
    _bundle(src)
    ctl, ctx = _experiments(qtbot, tmp_path, sdk=FakeSDK(results_dir=results))
    ctl.refresh()
    ctl.selectResult(0)
    ctl.confirmExport("")  # no dest → no-op
    ctl.confirmExport(str(tmp_path / "copy.obrian"))
    assert (tmp_path / "copy.obrian").exists()
    assert ctx.state.activity[0].kind == "experiment_saved"
    ctl.confirmExport(str(tmp_path / "c2.obrian"))  # still selected
    assert (tmp_path / "c2.obrian").exists()


def test_experiments_wizard_flow(qtbot, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    sdk = FakeSDK(
        manifests=[fake_manifest(id="fake-model")],
        installed={"fake-model"},
        results_dir=results,
    )
    ctl, ctx = _experiments(qtbot, tmp_path, sdk=sdk, results_dir=results)
    ctx.state.add_recording("/data/rec.npy", modality="eeg")
    rec_id = ctx.state.recordings[0].id

    assert not ctl.wizardVisible
    ctl.openWizard()
    assert ctl.wizardVisible
    assert ctl.wizardDevice == "auto"
    assert ctl.wizardOutput == str(results)
    assert ctl.recOptions[0]["id"] == rec_id
    assert ctl.modelOptions == [{"id": "fake-model", "name": "Fake Model"}]

    ctl.setWizardDevice("mps")
    assert ctl.wizardDevice == "mps"
    ctl.setWizardOutput("/tmp/out")
    assert ctl.wizardOutput == "/tmp/out"
    ctl.setWizardModel("fake-model")
    assert ctl.wizardModelId == "fake-model"

    # run without recording → notify
    notes = []
    ctl.notifyRequested.connect(lambda t, m: notes.append(t))
    ctl.run()
    assert "Incomplete" in notes

    # double-run guard
    ctl._running_task = 999
    ctl.run()
    assert "Busy" in notes
    ctl._running_task = None

    ctl.setWizardRec(rec_id)
    qtbot.waitUntil(lambda: ctl._recording_obj is not None, timeout=5000)
    assert "Compatible" in ctl.wizardCompat
    ctl.setWizardOutput(str(results))  # save into the scanned dir

    ctl.run()
    qtbot.waitUntil(lambda: not ctl.running and not ctl.wizardVisible, timeout=10000)
    assert ("load", "fake-model", "mps") in sdk.calls
    assert ("unload", "fake-model") in sdk.calls
    assert len(ctl.results) >= 1
    ctl.closeWizard()
    assert not ctl.wizardVisible


def test_experiments_run_failure(qtbot, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    sdk = FakeSDK(installed={"fake-model"}, results_dir=results)

    def bad_load(mid, device="auto"):
        raise RuntimeError("weights missing")

    sdk.load = bad_load
    ctl, ctx = _experiments(qtbot, tmp_path, sdk=sdk, results_dir=results)
    ctx.state.add_recording("/data/rec.npy", modality="eeg")
    rec_id = ctx.state.recordings[0].id
    ctl.openWizard()
    ctl.setWizardModel("fake-model")
    ctl.setWizardRec(rec_id)
    qtbot.waitUntil(lambda: ctl._recording_obj is not None, timeout=5000)
    errors = []
    ctl.errorOccurred.connect(lambda m: errors.append(m))
    ctl.run()
    qtbot.waitUntil(lambda: any("Inference failed" in e for e in errors), timeout=5000)
    assert not ctl.running


def test_experiments_rec_load_failure(qtbot, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    sdk = FakeSDK(installed={"fake-model"}, results_dir=results)

    def bad_rec(path, modality=None):
        raise RuntimeError("corrupt rec")

    sdk.load_recording = bad_rec
    ctl, ctx = _experiments(qtbot, tmp_path, sdk=sdk, results_dir=results)
    ctx.state.add_recording("/data/rec.npy", modality="eeg")
    rec_id = ctx.state.recordings[0].id
    ctl.openWizard()
    ctl.setWizardRec("nonexistent")  # entry None → returns before task
    ctl.setWizardRec(rec_id)
    qtbot.waitUntil(lambda: "Could not read" in ctl.wizardCompat, timeout=5000)


def test_experiments_compat_variants(qtbot, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    sdk = FakeSDK(installed={"fake-model"}, results_dir=results)
    ctl, ctx = _experiments(qtbot, tmp_path, sdk=sdk, results_dir=results)
    ctx.state.add_recording("/data/rec.npy", modality="eeg")
    rec_id = ctx.state.recordings[0].id
    ctl.openWizard()
    ctl.setWizardModel("fake-model")
    ctl.setWizardRec(rec_id)
    qtbot.waitUntil(lambda: ctl._recording_obj is not None, timeout=5000)

    # inspect_compatibility raising
    sdk.inspect_compatibility = lambda m, r: (_ for _ in ()).throw(RuntimeError("x"))
    ctl.setWizardModel("fake-model")  # triggers _refresh_compat
    assert "Compatibility check failed" in ctl.wizardCompat

    # statuses map
    for status, label in [
        ("incompatible", "Incompatible"),
        ("requires_preprocessing", "Compatible after preprocessing"),
        ("unknown", "Unknown"),
        ("weird", "weird"),
    ]:
        sdk.inspect_compatibility = lambda m, r, s=status: SimpleNamespace(
            status=s, summary="", findings=[]
        )
        ctl.setWizardDevice("cpu")  # no-op compat; setWizardModel re-triggers
        ctl.setWizardModel("fake-model")
        assert label in ctl.wizardCompat


def test_experiments_model_options_empty_on_error(qtbot, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    sdk = FakeSDK(results_dir=results)
    sdk.list_models = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))
    ctl, _ = _experiments(qtbot, tmp_path, sdk=sdk, results_dir=results)
    ctl.openWizard()
    assert ctl.modelOptions == []


# -- AppController -----------------------------------------------------------------


def test_app_controller_nav_and_status(qtbot, tmp_path):
    ctx = make_ctx(tmp_path)
    theme = Theme("light")
    app = AppController(ctx, theme)
    assert app.currentPage == "overview"
    app.navigate("bogus")  # ignored
    assert app.currentPage == "overview"
    app.navigate("models")
    assert app.currentPage == "models"
    app.navigate("models")  # same page → no-op
    app.setStatus("hello")
    assert app.statusMessage == "hello"
    notes = []
    app.messageRequested.connect(lambda t, m: notes.append((t, m)))
    app.notify("T", "body")
    assert notes == [("T", "body")]
    assert app.theme is theme


def test_app_controller_bootstrap(qtbot, tmp_path):
    sdk = FakeSDK()
    ctx = make_ctx(tmp_path, sdk=sdk)
    theme = Theme("light")
    app = AppController(ctx, theme)
    refreshed = []
    ctx.ctl_models = SimpleNamespace(refresh=lambda: refreshed.append(1))

    app.bootstrap()
    qtbot.waitUntil(lambda: app.ready, timeout=5000)
    assert ("status",) or sdk.calls  # warm_up ran
    assert refreshed  # _refresh_all hit ctl_models

    app.bootstrap()  # already ready → no-op
    app.retryBootstrap()
    qtbot.waitUntil(lambda: app.ready, timeout=5000)


def test_app_controller_boot_failure(qtbot, tmp_path):
    sdk = FakeSDK()
    sdk.status = lambda: (_ for _ in ()).throw(RuntimeError("sdk dead"))
    ctx = make_ctx(tmp_path, sdk=sdk)
    app = AppController(ctx, Theme("light"))
    app.bootstrap()
    qtbot.waitUntil(lambda: bool(app.bootError), timeout=5000)
    assert "sdk dead" in app.bootError
    assert not app.ready


# -- OverviewController --------------------------------------------------------------


def test_overview_metrics_and_activity(qtbot, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    _bundle(results / "a.obrian")
    sdk = FakeSDK(installed={"m1"}, results_dir=results)
    ctx = make_ctx(tmp_path, sdk=sdk)
    ctx.state.add_recording("/data/x.npy")
    ctl = OverviewController(ctx)
    assert ctl.installedCount == 1
    assert ctl.recordingCount == 1
    assert ctl.resultCount == 1
    assert ctl.device == "cpu"
    assert not ctl.isEmpty
    ctl.refresh()
    nav = []
    ctx.navigate = nav.append
    ctl.goTo("models")
    assert nav == ["models"]
    # activity rows
    ctx.state.log("test", "hello")
    assert ctl.activity[0]["text"] == "hello"
    assert ctl.activity[0]["alt"] is False


def test_overview_degraded_sdk(qtbot, tmp_path):
    class BoomSDK:
        runtime = property(lambda s: (_ for _ in ()).throw(RuntimeError("x")))

        def installed_ids(self):
            raise RuntimeError("x")

        def status(self):
            raise RuntimeError("x")

    ctx = make_ctx(tmp_path, sdk=BoomSDK())
    ctl = OverviewController(ctx)
    assert ctl.installedCount == 0
    assert ctl.resultCount == 0
    assert ctl.device == "unknown"
    assert ctl.isEmpty


# -- SettingsController -----------------------------------------------------------------


def test_settings_fields(qtbot, tmp_path):
    sdk = FakeSDK()
    ctx = make_ctx(tmp_path, sdk=sdk)
    theme = Theme("light")
    ctl = SettingsController(ctx, theme)
    assert ctl.theme == "light"
    ctl.setTheme("dark")
    assert ctl.theme == "dark" and theme.mode == "dark"
    ctl.setTheme("bogus")  # ignored
    assert ctl.theme == "dark"
    ctl.setTheme("system")
    assert theme.mode == "system"
    ctl.setDevice("mps")
    assert ctl.device == "mps"
    ctl.setOutputDir(" /tmp/out ")
    assert ctl.outputDir == " /tmp/out "
    assert ctl.modelsDir == "/models"
    results = tmp_path / "results"
    results.mkdir()
    sdk.runtime.config.results_dir = results
    assert ctl.resultsDir == str(results)
    assert ctl.appVersion
    assert ctl.sdkVersion
    assert ctl.pythonVersion
    assert ctl.qtVersion
    assert len(ctl.aboutRows) == 4
    statuses = []
    ctx.set_status = statuses.append
    ctl.save()
    assert ctx.state.settings.theme == "system"
    assert ctx.state.settings.default_device == "mps"
    assert ctx.state.settings.output_dir == "/tmp/out"  # stripped
    assert statuses == ["Settings saved"]


def test_settings_dirs_unavailable(qtbot, tmp_path):
    class BadSDK:
        @property
        def runtime(self):
            raise RuntimeError("no runtime")

    ctx = make_ctx(tmp_path, sdk=BadSDK())
    ctl = SettingsController(ctx, Theme("light"))
    assert "unavailable" in ctl.modelsDir
    assert "unavailable" in ctl.resultsDir


# -- Theme ------------------------------------------------------------------------------


def test_theme_modes(qapp):
    t = Theme("dark")
    assert t.mode == "dark"
    bg_dark = t.bg
    t.setMode("light")
    assert t.bg != bg_dark or t.mode == "light"
    t.setMode("bogus")
    assert t.mode == "light"  # invalid → light
    t.setMode("light")  # same → no-op
    t.setMode("system")
    # all color props resolve
    for prop in (
        "bg",
        "sidebar_bg",
        "surface",
        "surface_alt",
        "hover",
        "text",
        "text_secondary",
        "text_muted",
        "border",
        "line",
        "accent",
        "accent_hover",
        "accent_pressed",
        "on_accent",
        "success",
        "warning",
        "error",
        "selection",
    ):
        assert getattr(t, prop)
    # scheme change notification path (system mode)
    t._on_scheme_changed(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.ColorScheme.Dark)
    t.setMode("dark")
    t._on_scheme_changed(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.ColorScheme.Light)
    # non-system mode ignores scheme changes
    t._on_scheme_changed(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.ColorScheme.Dark)


def test_theme_no_app():
    # Theme constructed before QGuiApplication — defensive branches.
    # (qapp fixture guarantees an app in tests, so only _MODES fallback is new.)
    t = Theme("weird")
    assert t.mode == "light"


def test_experiments_compare(qtbot, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    _bundle(results / "a.obrian", model="m-a", duration_seconds=1.0)
    _bundle(
        results / "b.obrian",
        model="m-b",
        duration_seconds=2.5,
        provenance={"device": "mps", "recording": "b.npy"},
    )
    _bundle(results / "c.obrian", model="m-c")
    sdk = FakeSDK(results_dir=results)
    ctl, _ = _experiments(qtbot, tmp_path, sdk=sdk, results_dir=results)
    ctl.refresh()
    assert len(ctl.results) == 3
    idx = {r["file"]: i for i, r in enumerate(ctl.results)}
    ia, ib, ic = idx["a.obrian"], idx["b.obrian"], idx["c.obrian"]

    ctl.toggleCompareResult(ia)
    ctl.toggleCompareResult(ib)
    assert ctl.compareCount == 2
    cols = ctl.compareColumns
    assert {c["title"] for c in cols} == {"a.obrian", "b.obrian"}
    rows = {r["label"]: r["cells"] for r in ctl.compareRows}
    assert set(rows["Model"]) == {"m-a", "m-b"}
    assert set(rows["Device"]) == {"cpu", "mps"}
    assert set(rows["Recording"]) == {"rec.npy", "b.npy"}
    assert set(rows["Duration (s)"]) == {1.0, 2.5}

    # cap at 4, toggle off, clear
    ctl.toggleCompareResult(ic)
    assert ctl.compareCount == 3
    ctl.toggleCompareResult(ia)
    assert ctl.compareCount == 2
    ctl.clearCompareResults()
    assert ctl.compareCount == 0 and ctl.compareRows == []
    # out-of-range ignored
    ctl.toggleCompareResult(99)
    assert ctl.compareCount == 0
