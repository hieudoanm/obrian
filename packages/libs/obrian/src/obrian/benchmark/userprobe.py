"""User-facing downstream probe: the user's own recordings + labels.

The same frozen-embedding linear-probe protocol the benchmark lab uses,
pointed at data the user brings: a CSV of ``path,label[,subject]`` rows.
Split protocol honesty is preserved exactly — cross-subject folds when
subjects exist, per-subject within-subject when they have enough trials,
pooled-mixed always reported but labelled as leaky reference.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from obrian.benchmark.probe import embed_samples, evaluate_embeddings
from obrian.benchmark.tasks import BenchSample, BenchTask
from obrian.core.exceptions import ValidationError
from obrian.data.formats import load_recording


def read_probe_csv(path: str | Path) -> list[dict[str, Any]]:
    """Parse a probe CSV: ``path,label`` columns, optional ``subject``."""
    path = Path(path)
    if not path.is_file():
        raise ValidationError(f"Labels CSV not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])
        if "path" not in cols or "label" not in cols:
            raise ValidationError(
                f"{path.name} must have 'path' and 'label' columns "
                f"(optional 'subject'); found {sorted(cols) or 'none'}."
            )
        for i, row in enumerate(reader, start=2):  # header is line 1
            rec_path = (row.get("path") or "").strip()
            if not rec_path:
                raise ValidationError(f"{path.name} line {i}: empty path.")
            try:
                label = int((row.get("label") or "").strip())
            except ValueError as e:
                raise ValidationError(
                    f"{path.name} line {i}: label must be an integer class "
                    f"index, got {row.get('label')!r}."
                ) from e
            rows.append(
                {
                    "path": rec_path,
                    "label": label,
                    "subject": (row.get("subject") or "").strip() or None,
                }
            )
    if len(rows) < 4:
        raise ValidationError(
            f"{path.name} has {len(rows)} rows — a probe needs at least a "
            "handful of labelled recordings to mean anything."
        )
    labels = {r["label"] for r in rows}
    if len(labels) < 2:
        raise ValidationError(
            f"{path.name} has a single class ({sorted(labels)}) — there is "
            "nothing to classify. Probe labels need at least two classes."
        )
    return rows


def load_probe_samples(
    rows: list[dict[str, Any]],
    modality: str | None = None,
    base_dir: Path | None = None,
) -> list[BenchSample]:
    """Load recordings for probe rows. Subjects default to the file stem —
    one recording per subject is the honest assumption-free fallback only
    when no subject column exists at all."""
    samples: list[BenchSample] = []
    any_subjects = any(r["subject"] for r in rows)
    for row in rows:
        rec_path = Path(row["path"])
        if not rec_path.is_absolute() and base_dir is not None:
            rec_path = base_dir / rec_path
        if not rec_path.exists():
            raise ValidationError(f"Recording not found: {rec_path}")
        recording = load_recording(rec_path, modality=modality)
        subject = row["subject"]
        if subject is None:
            subject = rec_path.stem if not any_subjects else "unknown"
        samples.append(BenchSample(recording=recording, label=row["label"], subject=subject))
    return samples


def run_probe(
    handle: Any,
    rows: list[dict[str, Any]],
    modality: str | None = None,
    base_dir: Path | None = None,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Encode every row's recording and evaluate the frozen-embedding probe.

    Returns ``{n_samples, n_classes, embedding_dim, splits}`` where splits
    maps protocol name -> accuracy metrics, exactly the benchmark lab's
    vocabulary.
    """
    samples = load_probe_samples(rows, modality=modality, base_dir=base_dir)
    n_classes = len({s.label for s in samples})
    task = BenchTask(
        id="user-probe",
        modality=modality or "eeg",
        description="user-supplied labelled recordings",
        n_classes=n_classes,
        class_names=tuple(str(i) for i in sorted({s.label for s in samples})),
        loader=lambda: ([], []),
        min_samples_per_class=4,
    )
    X = embed_samples(handle, samples, batch_size=batch_size)
    splits = evaluate_embeddings(X, samples, task)
    return {
        "n_samples": len(samples),
        "n_classes": n_classes,
        "n_subjects": len({s.subject for s in samples}),
        "embedding_dim": int(X.shape[1]) if X.ndim == 2 else 0,
        "splits": splits,
    }
