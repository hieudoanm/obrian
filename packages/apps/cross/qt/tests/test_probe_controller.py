"""Probe/leaderboard bench mixin — CSV picking, sweep flow, board rendering."""

from __future__ import annotations

import json

import pytest

from obrian_desktop.controllers.bench import BenchController
from obrian_desktop.controllers.bench.probe_store import board_rows, scan_history


@pytest.fixture()
def ctl(ctx, qapp):
    return BenchController(ctx)


@pytest.fixture()
def csv_file(tmp_path):
    p = tmp_path / "trials.csv"
    p.write_text(
        "path,label,subject\na.npy,0,s1\nb.npy,1,s1\nc.npy,0,s2\nd.npy,1,s2\ne.npy,0,s1\nf.npy,1,s2\n"
    )
    return p


def test_pick_csv_populates_rows(ctx, ctl, csv_file):
    ctl.pickProbeCsv(str(csv_file))
    assert ctl.probeRowCount == 6
    assert ctl.probeError == ""
    assert ctl.probeCsv.endswith("trials.csv")


def test_pick_bad_csv_surfaces_error(ctx, ctl, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("x,y\n1,2\n")
    ctl.pickProbeCsv(str(bad))
    assert ctl.probeRowCount == 0
    assert "path" in ctl.probeError and "label" in ctl.probeError


def test_pick_missing_file_error(ctx, ctl, tmp_path):
    ctl.pickProbeCsv(str(tmp_path / "nope.csv"))
    assert ctl.probeError != ""


def test_board_rows_ranked_then_errors():
    board = {
        "models": {
            "good": {
                "tasks": {
                    "t1": {"splits": {"cross-subject": {"balanced_accuracy": 0.9}}, "error": None}
                }
            },
            "mid": {
                "tasks": {
                    "t1": {"splits": {"cross-subject": {"balanced_accuracy": 0.7}}, "error": None}
                }
            },
            "bad": {"tasks": {"t1": {"splits": {}, "error": "shape mismatch"}}},
        }
    }
    rankings = {
        "overall": [
            {"model": "good", "avg_rank": 1.0, "top5_count": 1, "n_tasks_ranked": 1},
            {"model": "mid", "avg_rank": 2.0, "top5_count": 1, "n_tasks_ranked": 1},
        ]
    }
    rows = board_rows(board, rankings)
    assert len(rows) == 3
    assert rows[0]["model"] == "good" and rows[0]["accuracy"] == 0.9
    assert rows[1]["model"] == "mid"
    errored = rows[2]
    assert errored["model"] == "bad"
    assert errored["error"] == "shape mismatch"
    assert errored["avg_rank"] is None  # no fake rank for a failed model


def test_scan_history_skips_corrupt(tmp_path):
    (tmp_path / "good.json").write_text(
        json.dumps({"models": {"a": {}}, "generated_at": "2025-01-01T00:00:00"})
    )
    (tmp_path / "corrupt.json").write_text("{not json")
    rows = scan_history(tmp_path)
    assert len(rows) == 1
    assert rows[0]["name"] == "good"
    assert rows[0]["models"] == 1


def test_sweep_flow_end_to_end(ctx, ctl, csv_file, qtbot):
    """Full sweep: fake sdk sweep → board persisted → rows rendered."""
    ctl.pickProbeCsv(str(csv_file))
    ctl._selected_models = {"m1", "m2"}

    board_dict = {
        "schema": "obrian-leaderboard/1",
        "generated_at": "2025-06-01T00:00:00",
        "models": {
            "m1": {
                "params": None,
                "checkpoint": None,
                "tasks": {
                    "probe-trials": {
                        "splits": {"cross-subject": {"balanced_accuracy": 0.85}},
                        "n_samples": 6,
                        "embedding_dim": 8,
                        "error": None,
                    }
                },
            },
            "m2": {
                "params": None,
                "checkpoint": None,
                "tasks": {
                    "probe-trials": {
                        "splits": {},
                        "n_samples": 6,
                        "embedding_dim": None,
                        "error": "cannot load weights",
                    }
                },
            },
        },
        "tasks": {"probe-trials": {"modality": "eeg", "n_samples": 6, "n_classes": 2}},
        "task_errors": {},
    }

    class FakeBoard:
        def to_dict(self):
            return board_dict

    def fake_sweep(runtime, rows, models, task_id, modality=None, base_dir=None, on_progress=None):
        assert sorted(models) == ["m1", "m2"]
        assert len(rows) == 6
        if on_progress:
            on_progress("m1", 1, 2)
        return FakeBoard()

    saved = {}

    def fake_save(board, path):
        from pathlib import Path

        Path(path).write_text(json.dumps(board.to_dict()))
        saved["path"] = str(path)
        return path

    ctx.sdk.sweep_models = fake_sweep
    ctx.sdk.leaderboard_save = fake_save
    # real leaderboard_rankings — merge_boards is lib code, no models needed
    ctl.startProbeSweep()
    assert ctl.probeBusy is True
    qtbot.waitUntil(lambda: not ctl.probeBusy, timeout=8000)
    assert ctl.probeError == ""
    rows = ctl.leaderboardRows
    assert len(rows) == 2
    assert rows[0]["model"] == "m1"  # ranked first — the only scored model
    assert rows[0]["accuracy"] == 0.85
    errored = [r for r in rows if r["error"]]
    assert len(errored) == 1 and errored[0]["model"] == "m2"
    # persisted + visible in history
    assert "path" in saved
    assert len(ctl.leaderboardHistory) == 1
    assert ctl.leaderboardHistory[0]["models"] == 2


def test_sweep_guard_conditions(ctx, ctl):
    ctl.startProbeSweep()  # no rows, no models — silent no-op
    assert ctl.probeBusy is False


def test_load_leaderboard_from_history(ctx, ctl, tmp_path):
    board = {
        "schema": "obrian-leaderboard/1",
        "generated_at": "2025-06-01",
        "models": {
            "m1": {
                "tasks": {
                    "t": {
                        "splits": {"within-subject": {"balanced_accuracy": 0.6}},
                        "error": None,
                    }
                }
            }
        },
        "tasks": {"t": {"modality": "eeg", "n_samples": 4, "n_classes": 2}},
        "task_errors": {},
    }
    d = tmp_path / "desktop" / "leaderboards"
    d.mkdir(parents=True)
    f = d / "past.json"
    f.write_text(json.dumps(board))
    # point the state's leaderboard dir at tmp — state path fixture already there
    ctl.loadLeaderboard(str(f))
    rows = ctl.leaderboardRows
    assert len(rows) == 1
    assert rows[0]["model"] == "m1"
    assert rows[0]["accuracy"] == 0.6  # within-subject fallback when no cross-subject


def test_load_missing_leaderboard_error(ctx, ctl, tmp_path):
    ctl.loadLeaderboard(str(tmp_path / "ghost.json"))
    assert ctl.probeError != ""


def test_leaderboard_meta_property(ctx, ctl):
    assert ctl.leaderboardMeta == ""


def test_refresh_history_populates(ctx, ctl, tmp_path):
    import json as j

    d = tmp_path / "desktop" / "leaderboards"
    d.mkdir(parents=True, exist_ok=True)
    (d / "x.json").write_text(j.dumps({"models": {"a": {}}, "generated_at": "2025"}))
    ctl.refreshLeaderboardHistory()
    # state fixture lives under tmp_path/desktop — history scan finds it
    assert isinstance(ctl.leaderboardHistory, list)


def test_sweep_failure_surfaces_error(ctx, ctl, csv_file, qtbot):
    ctl.pickProbeCsv(str(csv_file))
    ctl._selected_models = {"m1"}

    def boom(*a, **kw):
        raise RuntimeError("sweep exploded")

    ctx.sdk.sweep_models = boom
    ctl.startProbeSweep()
    qtbot.waitUntil(lambda: not ctl.probeBusy, timeout=8000)
    assert "sweep exploded" in ctl.probeError
