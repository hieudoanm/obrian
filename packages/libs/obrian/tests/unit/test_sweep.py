"""Probe sweep → leaderboard: models mocked at the runtime boundary so the
sweep/aggregation/ranking logic itself is what's tested."""

from pathlib import Path

import numpy as np
import pytest

from obrian.benchmark.leaderboard import Leaderboard
from obrian.benchmark.sweep import render_markdown, sweep_models


def _write_recording(path: Path, arr: np.ndarray, sr: float = 250.0) -> None:
    np.save(path, arr)
    path.with_suffix(path.suffix + ".json").write_text(
        f'{{"sampling_rate": {sr}, "modality": "eeg"}}'
    )


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(12):
        arr = rng.standard_normal((4, 200)).astype(np.float32)
        # bake a class-dependent offset into the data so a mean-reading
        # encoder genuinely separates classes — deterministic ranking
        arr += 3.0 * (i % 2)
        rec = tmp_path / f"rec{i}.npy"
        _write_recording(rec, arr)
        rows.append({"path": rec.name, "label": i % 2, "subject": f"sub{i % 3}"})
    return tmp_path, rows


class GoodHandle:
    """Embeddings separable by class — a strong probe result."""

    def encode(self, recording, **kwargs):
        arr = np.asarray(recording.data)
        signal = float(arr.mean())
        emb = np.array([signal, 1.0 - abs(signal)], dtype=np.float32)
        return {"output": {"embeddings": emb}, "metadata": {}, "provenance": {}}


class FlatHandle:
    """Constant embeddings — uninformative, probe at chance."""

    def encode(self, recording, **kwargs):
        return {
            "output": {"embeddings": np.zeros(2, dtype=np.float32)},
            "metadata": {},
            "provenance": {},
        }


class MockRuntime:
    def __init__(self, handles, fail_on=()):
        self.handles = handles
        self.fail_on = set(fail_on)
        self.unloaded = []

    def load(self, model, device="auto"):
        if model in self.fail_on:
            raise RuntimeError(f"weights corrupt for {model}")
        return self.handles[model]

    def unload(self, model):
        self.unloaded.append(model)


def _runtime():
    return MockRuntime({"good": GoodHandle(), "flat": FlatHandle()}, fail_on={"broken"})


class TestSweep:
    def test_board_populated_per_model(self, dataset):
        tmp_path, rows = dataset
        board = sweep_models(_runtime(), rows, ["good", "flat"], task_id="t1", base_dir=tmp_path)
        assert "good" in board.models
        assert "flat" in board.models
        good = board.models["good"]["tasks"]["t1"]
        assert good["error"] is None
        assert good["n_samples"] == 12
        assert good["splits"]

    def test_failure_is_a_row_never_fatal(self, dataset):
        tmp_path, rows = dataset
        board = sweep_models(_runtime(), rows, ["broken", "good"], task_id="t1", base_dir=tmp_path)
        broken = board.models["broken"]["tasks"]["t1"]
        assert "weights corrupt" in broken["error"]
        # the sweep continued past the failure
        assert board.models["good"]["tasks"]["t1"]["error"] is None

    def test_every_model_unloaded(self, dataset):
        tmp_path, rows = dataset
        rt = _runtime()
        sweep_models(rt, rows, ["good", "flat"], task_id="t1", base_dir=tmp_path)
        assert sorted(rt.unloaded) == ["flat", "good"]

    def test_rankings_rank_good_above_flat(self, dataset):
        tmp_path, rows = dataset
        board = sweep_models(_runtime(), rows, ["flat", "good"], task_id="t1", base_dir=tmp_path)
        overall = board.rankings()["overall"]
        assert overall[0]["model"] == "good"

    def test_progress_callback_fires(self, dataset):
        tmp_path, rows = dataset
        seen = []
        sweep_models(
            _runtime(),
            rows,
            ["good", "flat"],
            task_id="t1",
            base_dir=tmp_path,
            on_progress=lambda m, i, n: seen.append((m, i, n)),
        )
        assert [s[0] for s in seen] == ["good", "flat"]
        assert seen[0][1:] == (0, 2)

    def test_provided_board_is_reused(self, dataset):
        tmp_path, rows = dataset
        board = Leaderboard(device="cpu", obrian_version="0.0.0-test")
        out = sweep_models(_runtime(), rows, ["good"], task_id="t1", base_dir=tmp_path, board=board)
        assert out is board
        assert board.obrian_version == "0.0.0-test"


class TestMarkdown:
    def test_renders_ranked_table(self, dataset):
        tmp_path, rows = dataset
        board = sweep_models(
            _runtime(), rows, ["good", "flat", "broken"], task_id="t1", base_dir=tmp_path
        )
        md = render_markdown(board.to_dict(), "labels.csv")
        assert "## Frozen-embedding probe leaderboard" in md
        assert "| 1 | good |" in md
        assert "broken" in md and "failed" in md
        assert "pooled-mixed" in md  # the honesty footnote

    def test_leakiness_explained_in_footer(self, dataset):
        tmp_path, rows = dataset
        board = sweep_models(_runtime(), rows, ["good"], task_id="t1", base_dir=tmp_path)
        md = render_markdown(board.to_dict(), "x.csv")
        assert "reference-only" in md
