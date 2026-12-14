"""Frozen-embedding probe evaluation for benchmark tasks.

Every OBrian adapter emits embeddings through ``encode``; the benchmark treats
the model as a frozen feature extractor and scores it with a linear probe —
the same protocol used by EEG-Arena/bci.report, so results are comparable
across heterogeneous architectures without needing classifier heads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from obrian.benchmark.tasks import BenchSample, BenchTask


@dataclass(frozen=True)
class SplitSpec:
    """One evaluation split: name + sample indices."""

    name: str
    train: np.ndarray
    test: np.ndarray


def embed_samples(handle: Any, samples: list[BenchSample], batch_size: int = 8) -> np.ndarray:
    """Encode samples and mean-pool windowed outputs into one vector each.

    ``encode`` returns per-window embeddings for most adapters; the probe
    needs one vector per trial, so windows are averaged (matching the
    "cls_avg"-style pooling several adapters already expose).
    """
    feats: list[np.ndarray] = []
    for i in range(0, len(samples), batch_size):
        chunk = samples[i : i + batch_size]
        embs = []
        for s in chunk:
            result = handle.encode(s.recording)
            out = result["output"]
            arr = _embedding_array(out)
            embs.append(arr)
        feats.append(np.stack(embs))
    X = np.concatenate(feats, axis=0)
    return X.reshape(len(samples), -1)


def _embedding_array(output: Any) -> np.ndarray:
    """Normalise an adapter output dict/array to a 1-D or 2-D float array."""
    import numpy as np

    if isinstance(output, dict):
        for key in ("embeddings", "features", "output", "embedding"):
            if key in output:
                output = output[key]
                break
    arr = np.asarray(output, dtype=np.float32)
    # Drop leading singleton axes — adapters may return (1, windows, dim).
    while arr.ndim > 1 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim == 1:
        return arr
    # Pool every non-feature axis: (windows, dim) or (w1, w2, ..., dim)
    # all reduce to one vector per sample. Squeezing first keeps a
    # (1, windows, dim) batch from being flattened into windows*dim.
    return arr.reshape(-1, arr.shape[-1]).mean(axis=0)


def make_splits(samples: list[BenchSample], task: BenchTask, n_splits: int = 5) -> list[SplitSpec]:
    """Build evaluation splits.

    - ``within-subject``: one stratified split **per subject** — train and
      test never share a subject, matching the MOABB/bci.report
      within-session protocol. Subjects without enough trials per class
      are skipped; the reported score is the mean across subjects.
    - ``pooled-mixed``: one stratified shuffle over all samples ignoring
      subject — subjects appear in both train and test, so subject
      offsets leak. Kept for reference, not for ranking.
    - ``cross-*``: grouped by subject — measures cross-subject
      generalisation.
    """
    from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit

    y = np.array([s.label for s in samples])
    subjects = np.array([s.subject for s in samples])
    idx = np.arange(len(samples))
    splits: list[SplitSpec] = []

    min_class = min(np.bincount(y)) if y.size else 0
    if min_class >= task.min_samples_per_class:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
        for tr, te in sss.split(idx, y):
            splits.append(SplitSpec("pooled-mixed", tr, te))

    for subject in sorted(set(subjects.tolist())):
        mask = subjects == subject
        ys = y[mask]
        counts = np.bincount(ys)
        if counts.size and counts.min() >= max(task.min_samples_per_class, 4):
            sub_idx = idx[mask]
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
            for tr_pos, te_pos in sss.split(sub_idx, ys):
                splits.append(SplitSpec("within-subject", sub_idx[tr_pos], sub_idx[te_pos]))

    n_subjects = len(set(subjects.tolist()))
    k = min(n_splits, n_subjects)
    if k >= 2:
        gkf = GroupKFold(n_splits=k)
        for i, (tr, te) in enumerate(gkf.split(idx, y, subjects)):
            splits.append(SplitSpec(f"cross-subject-fold{i}", tr, te))

    return splits


def _probe_scores(
    Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray
) -> dict[str, float]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, alpha=1.0, class_weight="balanced"),
    )
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return {
        "accuracy": float(accuracy_score(yte, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
    }


def evaluate_embeddings(
    X: np.ndarray, samples: list[BenchSample], task: BenchTask
) -> dict[str, dict[str, float]]:
    """Run probe splits over an embedding matrix; returns per-split metrics."""
    y = np.array([s.label for s in samples])
    out: dict[str, dict[str, float]] = {}
    for split in make_splits(samples, task):
        scores = _probe_scores(X[split.train], y[split.train], X[split.test], y[split.test])
        key = split.name.split("-fold")[0] if "fold" in split.name else split.name
        if key not in out:
            out[key] = {"accuracy": [], "balanced_accuracy": [], "n_splits": 0}
        for m in ("accuracy", "balanced_accuracy"):
            out[key][m].append(scores[m])
        out[key]["n_splits"] += 1
    return {
        k: {
            "accuracy": float(np.mean(v["accuracy"])),
            "balanced_accuracy": float(np.mean(v["balanced_accuracy"])),
            "n_splits": v["n_splits"],
        }
        for k, v in out.items()
    }
