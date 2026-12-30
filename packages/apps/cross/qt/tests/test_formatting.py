"""Shared formatting helpers and inspect-metadata field updates."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


class TestFormattingHelpers:
    def test_fmt_size(self):
        from obrian_desktop.controllers.recordings.formatting import fmt_size

        assert fmt_size(None) == "—"
        assert fmt_size(512) == "512 B"
        assert fmt_size(2048) == "2.0 KB"
        assert fmt_size(3 * 1024**2) == "3.0 MB"
        assert fmt_size(2 * 1024**4) == "2.0 TB"

    def test_fmt_duration(self):
        from obrian_desktop.controllers.recordings.formatting import fmt_duration

        assert fmt_duration(None) == "—"
        assert fmt_duration(30) == "30.0 s"
        assert fmt_duration(125) == "2m 5s"
        assert fmt_duration(3700) == "1h 1m"

    def test_type_summary_counts(self):
        from obrian_desktop.controllers.recordings.formatting import type_summary

        assert type_summary([]) == "—"
        assert type_summary(["eeg"]) == "eeg"
        assert type_summary(["eeg", "eeg", "meg"]) == "eeg×2, meg"

    def test_cmp_str(self):
        from obrian_desktop.controllers.recordings.formatting import cmp_str

        assert cmp_str(None) == "—"
        assert cmp_str(2.5) == "2.5"
        assert cmp_str("x") == "x"
        assert cmp_str(list(range(100))) == "100 items"
        assert cmp_str([1, 2]) == "[1, 2]"

    def test_jsonable(self):
        from obrian_desktop.controllers.recordings.formatting import jsonable

        assert jsonable([1, 2]) == "[1, 2]"
        assert jsonable({"a": 1}) == '{"a": 1}'
        assert jsonable("plain") == "plain"

    def test_meta_update_keeps_concrete_modality(self):
        from obrian_desktop.controllers.recordings.formatting import meta_update

        out = meta_update({"ok": True, "modality": "unknown", "sfreq": 256.0, "shape": (2, 100)})
        assert "modality" not in out  # unknown never overwrites
        assert out["sfreq"] == 256.0
        assert out["status"] == "ok"
        assert out["metadata"]["shape"] == (2, 100)

    def test_meta_update_error_status(self):
        from obrian_desktop.controllers.recordings.formatting import meta_update

        out = meta_update({"ok": False, "error": "corrupt file"})
        assert out["status"] == "error"
        assert "corrupt" in out["status_detail"]
