"""Leaderboard/probe tests — synthetic embeddings, no weights or datasets."""

import numpy as np
import pytest

from obrian.benchmark.leaderboard import Leaderboard, ModelTaskResult
from obrian.benchmark.probe import evaluate_embeddings, make_splits
from obrian.benchmark.tasks import BenchSample, BenchTask, ensure_tasks, get_task, list_tasks
from obrian.data.recording import BrainRecording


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
    assert any(s.name.startswith("cross-subject") for s in splits)
    # every index used exactly once per split
    for s in splits:
        assert sorted(s.train.tolist() + s.test.tolist()) == list(range(len(samples)))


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
    assert {t.modality for t in list_tasks()} >= {"eeg", "fnirs", "fmri", "ieeg"}
