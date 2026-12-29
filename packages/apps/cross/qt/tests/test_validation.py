"""Central validation contract — coded findings, severities, blocking."""

from __future__ import annotations

import numpy as np

from obrian_desktop.core.validation import (
    validate_inspect,
    validate_recording,
)


def _meta(tmp_path, **kw):
    base = {
        "ok": True,
        "modality": "eeg",
        "sfreq": 256.0,
        "n_channels": 4,
        "n_samples": 512,
        "shape": [4, 512],
        "channel_names": ["C0", "C1", "C2", "C3"],
        "channel_types": ["eeg"] * 4,
        "channel_units": ["V"] * 4,
        "bad_channels": [],
        "has_positions": True,
        "format": "npy",
    }
    base.update(kw)
    return base


def test_clean_recording_has_no_errors():
    r = validate_inspect(_meta(None))
    assert r.valid and not r.errors
    assert r.findings == [] or all(f.severity == "info" for f in r.findings)


def test_missing_sfreq_warns_and_blocks_resample():
    r = validate_inspect(_meta(None, sfreq=None))
    f = next(f for f in r.findings if f.code == "missing-sfreq")
    assert f.severity == "warning" and "resample" in f.blocks
    assert "sampling_rate" in f.field and f.action
    assert r.valid  # warning, not invalid


def test_duplicate_channel_names_block_select():
    r = validate_inspect(_meta(None, channel_names=["C0", "C0", "C1", "C2"]))
    f = next(f for f in r.findings if f.code == "dup-channel-names")
    assert "select_channels" in f.blocks


def test_inconsistent_channel_meta_is_error():
    r = validate_inspect(_meta(None, channel_types=["eeg", "eeg"]))
    f = next(f for f in r.findings if f.code == "inconsistent-channel-meta")
    assert f.severity == "error" and not r.valid


def test_multi_array_npz_blocks_preprocess():
    r = validate_inspect(
        _meta(None, format="npz", arrays={"eeg": {"shape": [4, 100]}, "x": {"shape": [2, 2]}})
    )
    f = next(f for f in r.findings if f.code == "multi-array-npz")
    assert "preprocess" in f.blocks


def test_missing_positions_is_info_not_error():
    r = validate_inspect(_meta(None, has_positions=False))
    f = next(f for f in r.findings if f.code == "missing-positions")
    assert f.severity == "info" and r.valid


def test_unreadable_file_is_error():
    r = validate_inspect({"ok": False, "error": "boom"})
    assert not r.valid and r.findings[0].code == "unreadable"


def test_validate_recording_maps_sdk_findings(tmp_path):
    from obrian import BrainRecording

    p = tmp_path / "r.npy"
    np.save(p, np.zeros((4, 100), dtype=np.float32))
    rec = BrainRecording.from_file(p)  # no sidecar → sfreq unknown
    r = validate_recording(rec)
    codes = {f.code for f in r.findings}
    assert "missing-sfreq" in codes or "sdk-finding" in codes
    assert all(f.severity in ("error", "warning", "info") for f in r.findings)


def test_deterministic_ordering():
    meta = _meta(None, sfreq=None, has_positions=False, bad_channels=["C1"])
    r1 = validate_inspect(meta)
    r2 = validate_inspect(dict(reversed(list(meta.items()))))
    assert [f.code for f in r1.findings] == [f.code for f in r2.findings]
