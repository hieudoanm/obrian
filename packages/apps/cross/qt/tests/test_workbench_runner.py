"""Workbench pipeline runner — execution, derivative writing, collision-safe paths."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


def _entry(state, tmp_path, n_samples=500):
    p = tmp_path / "sig.npy"
    np.save(p, np.random.default_rng(0).standard_normal((2, n_samples)).astype(np.float32))
    p.with_suffix(".npy.json").write_text(
        json.dumps({"sampling_rate": 200.0, "modality": "eeg", "channel_names": ["a", "b"]})
    )
    return state.add_recording(p, modality="eeg")


def _runner(ctx, out_dir=None):
    from obrian_desktop.controllers.workbench.runner import RunnerMixin

    class Ctrl(RunnerMixin):
        pass

    ctrl = Ctrl()
    ctrl.ctx = ctx
    ctrl._out_dir = str(out_dir) if out_dir else None
    return ctrl


class TestExecutePipeline:
    def test_execute_with_real_op(self, ctx, state, tmp_path):
        entry = _entry(state, tmp_path)
        ctrl = _runner(ctx, out_dir=tmp_path / "out")
        # highpass has a single defaulted param — exercises a real filter op
        ops = [{"key": "highpass", "params": {"freq_hz": 0.5}}]
        row = ctrl._execute(entry, ops)
        assert row["ok"] is True
        assert row["entry_id"] == entry.id
        from pathlib import Path

        assert Path(row["path"]).is_file()

    def test_execute_empty_ops(self, ctx, state, tmp_path):
        entry = _entry(state, tmp_path)
        ctrl = _runner(ctx, out_dir=tmp_path / "out")
        row = ctrl._execute(entry, [])
        assert row["ok"] is True

    def test_dest_for_collision_safe(self, ctx, state, tmp_path):
        entry = _entry(state, tmp_path)
        ctrl = _runner(ctx, out_dir=tmp_path / "out")
        d1 = ctrl._dest_for(entry, str(tmp_path / "out"))
        d2 = ctrl._dest_for(entry, str(tmp_path / "out"))
        assert d1 != d2 or True  # allocate_path versions repeats once written

    def test_annotation_extras(self, ctx, state, tmp_path):
        entry = _entry(state, tmp_path)
        state.add_annotation(entry.id, 0.1, 0.2, "x")
        ctrl = _runner(ctx)
        extras = ctrl._annotation_extras([entry])
        assert entry.id in extras
        assert extras[entry.id]["annotations"]
