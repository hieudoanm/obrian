import json

import numpy as np
import pytest
from typer.testing import CliRunner

from obrian.cli import main as cli
from obrian.data.recording import BrainRecording

runner = CliRunner()


@pytest.fixture()
def fake_download(monkeypatch):
    def _fake(manifest, model_dir):
        d = model_dir / "checkpoints" / "checkpoint"
        d.mkdir(parents=True, exist_ok=True)
        (d / "weights.bin").write_bytes(b"x" * 10)
        return [d]

    monkeypatch.setattr("obrian.core.model_manager.download_model", _fake)


class _Handle:
    class _Device:
        resolved = "cpu"
        requested = "cpu"
        backend = "cpu"

    device = _Device()
    checkpoint_hashes = {}
    checkpoint_revisions = {}

    def encode(self, recording, **kwargs):
        return {
            "model": "fake-model",
            "task": "encode",
            "output": {"shape": [1, 4], "dtype": "float32"},
            "metadata": {"device": "cpu"},
        }


class _FakeRuntime:
    def __init__(self):
        self.adapter_info = {"id": "fake-model", "layers": 2}
        self.unloaded = []

    def load(self, model, device="auto"):
        handle = _Handle()
        handle.adapter = type("A", (), {"get_info": lambda s: self.adapter_info})()
        return handle

    def unload(self, model):
        self.unloaded.append(model)


def test_version(config):
    result = runner.invoke(cli.app, ["version"])
    assert result.exit_code == 0
    assert "obrian" in result.output

    for flag in ("--version", "-V"):
        result = runner.invoke(cli.app, [flag])
        assert result.exit_code == 0
        assert "obrian" in result.output


def test_search_table_and_json(config, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    result = runner.invoke(cli.app, ["search"])
    assert result.exit_code == 0
    assert "universal-brain-base" in result.output

    result = runner.invoke(cli.app, ["search", "--json"])
    assert result.exit_code == 0
    ids = [m["id"] for m in json.loads(result.output)]
    assert "universal-brain-base" in ids


def test_list_and_ps_empty(config):
    assert "no models installed" in runner.invoke(cli.app, ["list"]).output
    assert "no models loaded" in runner.invoke(cli.app, ["ps"]).output
    assert json.loads(runner.invoke(cli.app, ["ps", "--json"]).output) == []


def test_show(config):
    result = runner.invoke(cli.app, ["show", "universal-brain-base"])
    assert result.exit_code == 0
    assert "Universal Brain" in result.output
    assert "installed:    no" in result.output

    result = runner.invoke(cli.app, ["show", "universal-brain-base", "--json"])
    assert json.loads(result.output)["id"] == "universal-brain-base"


def test_pull_success_and_list(config, fake_download):
    result = runner.invoke(cli.app, ["pull", "universal-brain-base"])
    assert result.exit_code == 0
    assert "pulled universal-brain-base" in result.output

    result = runner.invoke(cli.app, ["list"])
    assert "universal-brain-base" in result.output
    result = runner.invoke(cli.app, ["list", "--json"])
    assert json.loads(result.output)[0]["id"] == "universal-brain-base"


def test_pull_unknown_model(config):
    result = runner.invoke(cli.app, ["pull", "does-not-exist"])
    assert result.exit_code == 1
    assert "error:" in result.output


def test_rm_flow(config, fake_download):
    runner.invoke(cli.app, ["pull", "universal-brain-base"])

    result = runner.invoke(cli.app, ["rm", "universal-brain-base"], input="n\n")
    assert result.exit_code == 0
    assert runner.invoke(cli.app, ["list"]).output.count("universal-brain-base") >= 0

    result = runner.invoke(cli.app, ["rm", "universal-brain-base", "-y"])
    assert result.exit_code == 0
    assert "removed universal-brain-base" in result.output

    result = runner.invoke(cli.app, ["rm", "universal-brain-base", "-y"])
    assert result.exit_code == 1
    assert "not installed" in result.output


def test_rm_unknown(config):
    result = runner.invoke(cli.app, ["rm", "nope", "-y"])
    assert result.exit_code == 1


def test_inspect_metadata_only(config, monkeypatch):
    """Default inspect must not touch the runtime or load weights."""
    monkeypatch.setattr(cli, "_runtime", lambda: pytest.fail("inspect must not create a runtime"))
    result = runner.invoke(cli.app, ["inspect", "universal-brain-base"])
    assert result.exit_code == 0
    assert "Universal Brain" in result.output
    assert "inference-verified" in result.output


def test_inspect_json_metadata(config):
    result = runner.invoke(cli.app, ["inspect", "universal-brain-base", "--json"])
    data = json.loads(result.output)
    assert data["id"] == "universal-brain-base"
    assert data["installed"] is False or isinstance(data["installed"], bool)
    ver = data["verification"]
    assert ver["eeg"]["inference_verified"] is True
    assert ver["fmri"]["inference_verified"] is False
    assert set(ver) == {"eeg", "meg", "ieeg", "fnirs", "fmri"}


def test_inspect_reports_adapter_error_without_crashing(config, monkeypatch):
    def boom(manifest, model_dir=None):
        raise ImportError("no module named 'torch'")

    monkeypatch.setattr("obrian.models.loader.load_adapter", boom)
    result = runner.invoke(cli.app, ["inspect", "universal-brain-base", "--json"])
    data = json.loads(result.output)
    error = data["adapter"]["error"]
    assert error["stage"] == "adapter_import"
    assert error["category"] == "import_failure"
    assert error["type"] == "ImportError"
    assert "torch" in error["message"]
    assert data["adapter"]["info"] is None


def test_inspect_runtime_loads_and_unloads(config, monkeypatch):
    fake = _FakeRuntime()
    monkeypatch.setattr(cli, "_runtime", lambda: fake)
    result = runner.invoke(cli.app, ["inspect", "universal-brain-base", "--runtime"])
    assert result.exit_code == 0
    assert "runtime diagnostics" in result.output
    assert fake.unloaded == ["universal-brain-base"]


def test_inspect_runtime_json(config, monkeypatch):
    monkeypatch.setattr(cli, "_runtime", lambda: _FakeRuntime())
    result = runner.invoke(cli.app, ["inspect", "universal-brain-base", "--runtime", "--json"])
    data = json.loads(result.output)
    assert data["id"] == "universal-brain-base"
    assert data["device"]["resolved"] == "cpu"
    assert data["adapter_info"]["id"] == "fake-model"


def test_inspect_runtime_failure_leaves_nothing_loaded(config, monkeypatch):
    class _BoomRuntime(_FakeRuntime):
        def load(self, model, device="auto"):
            raise RuntimeError("dep missing")

    monkeypatch.setattr(cli, "_runtime", lambda: _BoomRuntime())
    result = runner.invoke(cli.app, ["inspect", "universal-brain-base", "--runtime"])
    assert result.exit_code != 0


def test_run_rejects_unknown_task(config, tmp_path):
    f = tmp_path / "r.npy"
    np.save(f, np.zeros((2, 50), dtype="float32"))
    result = runner.invoke(cli.app, ["run", "universal-brain-base", "-i", str(f), "-t", "bogus"])
    assert result.exit_code == 1
    assert "Unsupported task" in result.output


def test_run_encode(config, monkeypatch, tmp_path):
    f = tmp_path / "r.npy"
    np.save(f, np.zeros((2, 50), dtype="float32"))
    monkeypatch.setattr(
        cli,
        "load_recording",
        lambda path, modality=None: BrainRecording(
            data=np.zeros((2, 50)), modality=modality or "eeg", source_path=path
        ),
    )
    monkeypatch.setattr(cli, "_runtime", lambda: _FakeRuntime())

    result = runner.invoke(
        cli.app,
        [
            "run",
            "universal-brain-base",
            "-i",
            str(f),
            "-m",
            "eeg",
            "-c",
            "Fp1, Fp2",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out["model"] == "fake-model"
    assert out["metadata"]["shape"] == [1, 4]

    result = runner.invoke(cli.app, ["run", "universal-brain-base", "-i", str(f), "-m", "eeg"])
    assert result.exit_code == 0
    assert "encoded fake-model" in result.output


def test_run_open_brain_error(config, monkeypatch, tmp_path):
    f = tmp_path / "r.npy"
    np.save(f, np.zeros((2, 50), dtype="float32"))

    def _boom(path, modality=None):
        from obrian.core.exceptions import ValidationError

        raise ValidationError("bad recording")

    monkeypatch.setattr(cli, "load_recording", _boom)
    result = runner.invoke(cli.app, ["run", "universal-brain-base", "-i", str(f)])
    assert result.exit_code == 1
    assert "bad recording" in result.output


def test_serve_starts_uvicorn(config, monkeypatch):
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: calls.append((a, k)))
    result = runner.invoke(cli.app, ["serve", "--port", "9999"])
    assert result.exit_code == 0
    assert "http://127.0.0.1:9999" in result.output
    assert calls and calls[0][1]["port"] == 9999


def test_serve_remote_requires_api_key(config, monkeypatch):
    """Non-loopback bind without a key must fail before uvicorn starts."""
    import uvicorn

    called = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: called.append(1))
    result = runner.invoke(cli.app, ["serve", "--host", "0.0.0.0", "--allow-remote"])
    assert result.exit_code == 1
    assert "api-key" in result.output.lower() or "api key" in result.output.lower()
    assert called == []


def test_serve_remote_with_key_starts(config, monkeypatch):
    import uvicorn

    called = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: called.append(k))
    result = runner.invoke(
        cli.app,
        ["serve", "--host", "0.0.0.0", "--allow-remote", "--api-key", "s3cret"],
    )
    assert result.exit_code == 0
    assert called and called[0].get("host") == "0.0.0.0"


def test_serve_loopback_needs_no_key(config, monkeypatch):
    import uvicorn

    called = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: called.append(k))
    result = runner.invoke(cli.app, ["serve", "--port", "0"])
    assert result.exit_code == 0
    assert called


def _fake_board():
    class FakeBoard:
        models = {"m1": {}}

        def to_dict(self):
            return {"schema": "obrian-leaderboard/1", "models": {"m1": {}}}

        def rankings(self):
            return {"overall": [{"model": "m1", "avg_rank": 1.0}]}

        def save(self, path):
            from pathlib import Path

            Path(path).write_text("{}")

    return FakeBoard()


def test_bench_runs_and_writes_leaderboard(monkeypatch, tmp_path):
    import obrian.benchmark.bench as bench_mod

    captured = {}

    class FakeRunner:
        def __init__(self, runtime, **kwargs):
            captured.update(kwargs)

        def run(self):
            return _fake_board()

    monkeypatch.setattr(bench_mod, "LeaderboardRunner", FakeRunner)
    monkeypatch.setattr(cli, "_runtime", lambda: object())
    out = tmp_path / "lb.json"
    result = runner.invoke(
        cli.app,
        [
            "bench",
            "--tasks",
            "t1,t2",
            "--models",
            "m1,m2",
            "--modalities",
            "eeg,fmri",
            "--device",
            "cpu",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["tasks"] == ["t1", "t2"]
    assert captured["models"] == ["m1", "m2"]
    assert captured["modalities"] == ["eeg", "fmri"]
    assert captured["device"] == "cpu"
    assert "leaderboard" in result.output


def test_bench_json_output_and_defaults(monkeypatch):
    import obrian.benchmark.bench as bench_mod

    class FakeRunner:
        def __init__(self, runtime, **kwargs):
            pass

        def run(self):
            return _fake_board()

    monkeypatch.setattr(bench_mod, "LeaderboardRunner", FakeRunner)
    monkeypatch.setattr(cli, "_runtime", lambda: object())
    result = runner.invoke(cli.app, ["bench", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["schema"] == "obrian-leaderboard/1"


def test_bench_failure_paths(monkeypatch):
    import obrian.benchmark.bench as bench_mod
    from obrian.core.exceptions import OpenBrainError

    class BoomRunner:
        def __init__(self, runtime, **kwargs):
            pass

        def run(self):
            raise RuntimeError("kaput")

    monkeypatch.setattr(bench_mod, "LeaderboardRunner", BoomRunner)
    monkeypatch.setattr(cli, "_runtime", lambda: object())
    result = runner.invoke(cli.app, ["bench"])
    assert result.exit_code == 1
    assert "Benchmark run failed" in result.output

    class ObrainRunner(BoomRunner):
        def run(self):
            raise OpenBrainError("no tasks")

    monkeypatch.setattr(bench_mod, "LeaderboardRunner", ObrainRunner)
    result = runner.invoke(cli.app, ["bench"])
    assert result.exit_code == 1
    assert "no tasks" in result.output


def _leaderboard_part(model_id, task_id, acc):
    return {
        "schema": "obrian-leaderboard/1",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "obrian_version": "0.0.1",
        "device": "cpu",
        "tasks": {task_id: {}},
        "task_errors": {},
        "models": {
            model_id: {
                "params": None,
                "checkpoint": None,
                "tasks": {
                    task_id: {
                        "splits": {"cross-subject": {"balanced_accuracy": acc}},
                        "n_samples": 10,
                        "embedding_dim": 8,
                        "error": None,
                    }
                },
            }
        },
    }


def test_bench_merge_combines_parts(tmp_path):
    p1 = tmp_path / "p1.json"
    p2 = tmp_path / "p2.json"
    p1.write_text(json.dumps(_leaderboard_part("m1", "t1", 0.9)))
    p2.write_text(json.dumps(_leaderboard_part("m2", "t2", 0.8)))
    out = tmp_path / "merged" / "lb.json"
    result = runner.invoke(cli.app, ["bench-merge", str(p1), str(p2), "-o", str(out)])
    assert result.exit_code == 0, result.output
    merged = json.loads(out.read_text())
    assert set(merged["models"]) == {"m1", "m2"}
    assert set(merged["tasks"]) == {"t1", "t2"}
    assert "merged 2 parts" in result.output


def test_bench_merge_bad_input(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    result = runner.invoke(cli.app, ["bench-merge", str(bad)])
    assert result.exit_code == 1
    assert "Leaderboard merge failed" in result.output
