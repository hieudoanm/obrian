"""Leaderboard/probe tests — synthetic embeddings, no weights or datasets."""

import numpy as np
import pytest

from obrian.benchmark.bench import LeaderboardRunner
from obrian.benchmark.leaderboard import Leaderboard, ModelTaskResult
from obrian.benchmark.probe import evaluate_embeddings, make_splits
from obrian.benchmark.tasks import (
    BenchSample,
    BenchTask,
    ensure_tasks,
    get_task,
    list_tasks,
    register_task,
)
from obrian.data.recording import BrainRecording
from obrian.models.manifest import ModelManifest


def _rec(seed: int = 0) -> BrainRecording:
    rng = np.random.default_rng(seed)
    return BrainRecording.from_array(
        rng.standard_normal((4, 64)), modality="eeg", sampling_rate=250.0
    )


def _samples(n_per_class: int = 20, n_classes: int = 2, n_subjects: int = 4):
    samples = []
    for c in range(n_classes):
        for s in range(n_subjects):
            for i in range(n_per_class):
                samples.append(
                    BenchSample(
                        recording=_rec(seed=c * 1000 + s * 100 + i),
                        label=c,
                        subject=f"subj{s}",
                    )
                )
    return samples


def _task() -> BenchTask:
    return BenchTask(
        id="t-synth",
        modality="eeg",
        description="synthetic",
        n_classes=2,
        class_names=("a", "b"),
        loader=lambda: ([], []),
    )


def test_make_splits_within_and_cross():
    samples = _samples()
    splits = make_splits(samples, _task())
    kinds = {s.name.split("-fold")[0] for s in splits}
    assert "within-subject" in kinds
    assert "pooled-mixed" in kinds
    assert any(s.name.startswith("cross-subject") for s in splits)
    # pooled + cross splits cover every index exactly once
    for s in splits:
        if s.name in ("within-subject", "pooled-mixed") or s.name.startswith("cross-subject"):
            covered = sorted(s.train.tolist() + s.test.tolist())
            if s.name == "pooled-mixed" or s.name.startswith("cross-subject"):
                assert covered == list(range(len(samples)))


def test_within_subject_splits_are_subject_pure():
    """Each within-subject split must keep train and test on one subject —
    no subject leakage, matching the MOABB/bci.report protocol."""
    samples = _samples(n_per_class=12, n_classes=2, n_subjects=3)
    splits = [s for s in make_splits(samples, _task()) if s.name == "within-subject"]
    assert len(splits) == 3  # one per eligible subject
    subjects = np.array([s.subject for s in samples])
    for split in splits:
        used = set(subjects[split.train].tolist()) | set(subjects[split.test].tolist())
        assert len(used) == 1
        tr_subj = subjects[split.train][0]
        assert tr_subj == subjects[split.test][0]
        assert not set(split.train.tolist()) & set(split.test.tolist())


def test_embedding_array_pools_windowed_outputs():
    """(1, windows, dim) adapter outputs must mean-pool over windows, not
    concatenate them into a windows*dim vector."""
    from obrian.benchmark.probe import _embedding_array

    rng = np.random.default_rng(0)
    windows, dim = 5, 8
    w = rng.standard_normal((windows, dim)).astype(np.float32)
    # leading singleton batch dim — the reported bug shape
    out = _embedding_array({"embeddings": w[None, :, :]})
    assert out.shape == (dim,)
    assert np.allclose(out, w.mean(axis=0), atol=1e-6)
    # plain (windows, dim)
    assert np.allclose(_embedding_array(w), w.mean(axis=0), atol=1e-6)
    # deeper window axes also pool to dim
    w4 = rng.standard_normal((1, 2, 3, dim)).astype(np.float32)
    assert _embedding_array(w4).shape == (dim,)
    # 1-D and scalar outputs pass through
    assert _embedding_array(np.zeros(4, dtype=np.float32)).shape == (4,)
    assert _embedding_array(2.5).shape == (1,)


def test_evaluate_embeddings_perfectly_separable():
    samples = _samples(n_per_class=10)
    # class-conditional embeddings: label 1 shifted in dim 0
    X = np.array([[s.label * 5.0] + [0.0] * 7 for s in samples])
    out = evaluate_embeddings(X, samples, _task())
    assert out["within-subject"]["balanced_accuracy"] == pytest.approx(1.0)
    assert out["cross-subject"]["balanced_accuracy"] == pytest.approx(1.0)


def test_leaderboard_aggregation_and_ranking():
    lb = Leaderboard(device="cpu", obrian_version="0.0.0")
    lb.add_task("t1", "eeg", 100, 2)
    lb.add_task("t2", "eeg", 100, 2)
    # model-a good on both, model-b mediocre, model-c fails t2
    for mid, scores in (("a", (0.9, 0.9)), ("b", (0.6, 0.6)), ("c", (0.7, None))):
        for tid, sc in zip(("t1", "t2"), scores, strict=True):
            lb.add_model_result(
                mid,
                tid,
                ModelTaskResult(
                    task_id=tid,
                    modality="eeg",
                    splits={"cross-subject": {"balanced_accuracy": sc}} if sc else {},
                    error=None if sc else "boom",
                    n_samples=100,
                ),
                params=1000,
            )
    d = lb.to_dict()
    assert d["schema"] == "obrian-leaderboard/1"
    ranks = {r["model"]: r for r in d["rankings"]["overall"]}
    assert ranks["a"]["avg_rank"] == pytest.approx(1.0)
    # t1 ranks: a(0.9)=1, c(0.7)=2, b(0.6)=3 ; t2 ranks: a=1, b=2
    # a: (1+1)/2=1.0 ; b: (3+2)/2=2.5 ; c: only t1 -> 2.0
    assert ranks["c"]["avg_rank"] == pytest.approx(2.0)
    assert ranks["b"]["avg_rank"] == pytest.approx(2.5)
    assert ranks["a"]["top5_count"] == 2


def test_leaderboard_save_roundtrip(tmp_path):
    lb = Leaderboard(device="cpu", obrian_version="0.0.0")
    lb.add_task("t1", "eeg", 10, 2)
    p = lb.save(tmp_path / "lb.json")
    import json

    d = json.loads(p.read_text())
    assert d["schema"] == "obrian-leaderboard/1"
    assert d["tasks"]["t1"]["modality"] == "eeg"


def test_task_registry_tasks_registered():
    ensure_tasks()
    ids = {t.id for t in list_tasks()}
    assert "eeg-bnci2014-001-mi" in ids
    assert get_task("eeg-bnci2014-001-mi").n_classes == 4
    # non-EEG modalities registered (loaders fetch datasets lazily)
    assert "fnirs-nback-ds007554" in ids
    assert "fmri-haxby-schaefer400" in ids
    assert "ieeg-graphoelements-nm000182" in ids
    assert {t.modality for t in list_tasks()} >= {"eeg", "fnirs", "fmri", "ieeg", "meg"}


# -- LeaderboardRunner ----------------------------------------------------


class _FakeHandle:
    def __init__(self, emb):
        self._emb = emb
        self.unloaded = False

    def encode(self, recording):
        return {"output": {"embeddings": self._emb}}

    def unload(self):
        self.unloaded = True


class _FakeRuntime:
    def __init__(self, manifests, emb=None, fail_load=()):
        self._manifests = manifests
        self._emb = emb if emb is not None else np.zeros(8, dtype=np.float32)
        self._fail_load = set(fail_load)
        self.loaded: list[str] = []
        self.handles: dict[str, _FakeHandle] = {}

    def list_models(self):
        return self._manifests

    def load(self, model_id, device="auto"):
        if model_id in self._fail_load:
            raise RuntimeError("no weights")
        self.loaded.append(model_id)
        h = _FakeHandle(self._emb)
        self.handles[model_id] = h
        return h


def _manifest(mid, modalities=("eeg",), params=1000):
    return ModelManifest(
        id=mid, name=mid, modalities=list(modalities), architecture={"params": params}
    )


def _register_synth_task(task_id="t-runner", modality="eeg", fail=False):
    def loader():
        if fail:
            raise RuntimeError("dataset unavailable")
        return _samples(n_per_class=12, n_classes=2, n_subjects=3), ["a", "b"]

    register_task(
        BenchTask(
            id=task_id,
            modality=modality,
            description="synthetic runner task",
            n_classes=2,
            class_names=("a", "b"),
            loader=loader,
        )
    )


def test_runner_scores_models_and_ranks():
    _register_synth_task("t-runner-ok")
    rt = _FakeRuntime(
        [_manifest("m1"), _manifest("m2")],
        emb=np.tile(np.arange(8, dtype=np.float32), (1,)),
    )
    # give m2 a different (still constant) embedding → probe can't separate;
    # scores still recorded, ranks produced
    board = LeaderboardRunner(rt, tasks=["t-runner-ok"], models=["m1", "m2"]).run()
    d = board.to_dict()
    assert set(d["models"]) == {"m1", "m2"}
    entry = d["models"]["m1"]["tasks"]["t-runner-ok"]
    assert entry["error"] is None
    assert entry["splits"]["within-subject"]["balanced_accuracy"] is not None
    assert d["models"]["m1"]["params"] == 1000
    assert rt.handles["m1"].unloaded
    assert len(d["rankings"]["overall"]) == 2


def test_runner_skips_modality_mismatch():
    _register_synth_task("t-runner-fmri", modality="fmri")
    rt = _FakeRuntime([_manifest("eeg-only", ("eeg",))])
    board = LeaderboardRunner(rt, tasks=["t-runner-fmri"], models=["eeg-only"]).run()
    entry = board.to_dict()["models"]["eeg-only"]["tasks"]["t-runner-fmri"]
    assert "modality" in entry["error"]


def test_runner_continues_on_load_failure():
    _register_synth_task("t-runner-fail")
    rt = _FakeRuntime([_manifest("bad"), _manifest("good")], fail_load={"bad"})
    board = LeaderboardRunner(rt, tasks=["t-runner-fail"], models=["bad", "good"]).run()
    d = board.to_dict()
    assert "load failed" in d["models"]["bad"]["tasks"]["t-runner-fail"]["error"]
    assert d["models"]["good"]["tasks"]["t-runner-fail"]["error"] is None


def test_runner_tolerates_task_loader_failure():
    _register_synth_task("t-runner-boom", fail=True)
    _register_synth_task("t-runner-fine")
    rt = _FakeRuntime([_manifest("m1")])
    board = LeaderboardRunner(rt, tasks=["t-runner-boom", "t-runner-fine"], models=["m1"]).run()
    d = board.to_dict()
    assert "t-runner-boom" not in d["tasks"]
    assert "t-runner-fine" in d["models"]["m1"]["tasks"]
    assert "t-runner-boom" in d["task_errors"]
    assert "dataset unavailable" in d["task_errors"]["t-runner-boom"]


def test_runner_models_all_filtered_by_task_modality():
    _register_synth_task("t-runner-eeg2")
    rt = _FakeRuntime([_manifest("eeg-m", ("eeg",)), _manifest("fmri-m", ("fmri",))])
    board = LeaderboardRunner(rt, tasks=["t-runner-eeg2"], models="all").run()
    assert rt.loaded == ["eeg-m"]
    assert "fmri-m" not in board.to_dict()["models"]


def test_merge_boards_unions_and_recomputes_ranks():
    from obrian.benchmark.leaderboard import merge_boards

    part_a = {
        "schema": "obrian-leaderboard/1",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "obrian_version": "0.1.0",
        "device": "cpu",
        "tasks": {"t-eeg": {"modality": "eeg", "n_samples": 10, "n_classes": 2}},
        "models": {
            "m1": {
                "params": 100,
                "checkpoint": None,
                "tasks": {
                    "t-eeg": {
                        "splits": {"cross-subject": {"balanced_accuracy": 0.9}},
                        "n_samples": 10,
                        "embedding_dim": 8,
                        "error": None,
                    }
                },
            },
            "m2": {
                "params": None,
                "checkpoint": None,
                "tasks": {
                    "t-eeg": {
                        "splits": {"cross-subject": {"balanced_accuracy": 0.5}},
                        "n_samples": 10,
                        "embedding_dim": 8,
                        "error": None,
                    }
                },
            },
        },
        "rankings": {},
    }
    part_b = {
        "schema": "obrian-leaderboard/1",
        "generated_at": "2026-01-02T00:00:00+00:00",
        "obrian_version": "0.1.0",
        "device": "cpu",
        "tasks": {"t-meg": {"modality": "meg", "n_samples": 5, "n_classes": 2}},
        "models": {
            "m1": {
                "params": 100,
                "checkpoint": None,
                "tasks": {
                    "t-meg": {
                        "splits": {"cross-subject": {"balanced_accuracy": 0.7}},
                        "n_samples": 5,
                        "embedding_dim": 8,
                        "error": None,
                    }
                },
            },
            "m3": {
                "params": 200,
                "checkpoint": None,
                "tasks": {
                    "t-meg": {
                        "splits": {"cross-subject": {"balanced_accuracy": 0.8}},
                        "n_samples": 5,
                        "embedding_dim": 8,
                        "error": None,
                    }
                },
            },
        },
        "rankings": {},
    }
    merged = merge_boards([part_a, part_b])
    assert set(merged["tasks"]) == {"t-eeg", "t-meg"}
    assert set(merged["models"]) == {"m1", "m2", "m3"}
    assert merged["models"]["m1"]["tasks"].keys() == {"t-eeg", "t-meg"}
    # m1 ranked on both tasks → n_tasks_ranked=2; m3 only t-meg
    overall = {r["model"]: r for r in merged["rankings"]["overall"]}
    assert overall["m1"]["n_tasks_ranked"] == 2
    assert overall["m3"]["n_tasks_ranked"] == 1
    # t-meg ranks: m3 (0.8) > m1 (0.7)
    assert merged["rankings"]["tasks"]["t-meg"] == {"m3": 1, "m1": 2}
    assert merged["generated_at"] == "2026-01-02T00:00:00+00:00"
    with pytest.raises(ValueError):
        merge_boards([])
