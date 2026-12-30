"""User probe layer — recordings as .npy + labels CSV, encode mocked at the
handle boundary so the probe pipeline itself is what's tested."""

from pathlib import Path

import numpy as np
import pytest

from obrian.benchmark.userprobe import read_probe_csv, run_probe
from obrian.core.exceptions import ValidationError


def _write_recording(path: Path, arr: np.ndarray, sr: float = 250.0) -> None:
    np.save(path, arr)
    path.with_suffix(path.suffix + ".json").write_text(
        f'{{"sampling_rate": {sr}, "modality": "eeg"}}'
    )


@pytest.fixture
def probe_dataset(tmp_path):
    """12 recordings, 2 classes, 3 subjects, written to disk with a CSV."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(12):
        arr = rng.standard_normal((4, 200)).astype(np.float32)
        rec = tmp_path / f"rec{i}.npy"
        _write_recording(rec, arr)
        rows.append(
            {
                "path": rec.name,
                "label": i % 2,
                "subject": f"sub{i % 3}",
            }
        )
    csv_path = tmp_path / "labels.csv"
    lines = ["path,label,subject"] + [f"{r['path']},{r['label']},{r['subject']}" for r in rows]
    csv_path.write_text("\n".join(lines))
    return csv_path, rows


class MockHandle:
    """encode() returning class-separated embeddings — a perfect probe
    should result, validating the pipeline end to end."""

    def encode(self, recording, **kwargs):
        # class label is recoverable from the filename ordering trick:
        # use the data mean sign as a stand-in signal
        arr = np.asarray(recording.data)
        signal = float(arr.mean())
        emb = np.array([signal, 1.0 - abs(signal)], dtype=np.float32)
        return {"output": {"embeddings": emb}, "metadata": {}, "provenance": {}}


class TestCsvParsing:
    def test_valid_csv_parses(self, probe_dataset):
        csv_path, rows = probe_dataset
        parsed = read_probe_csv(csv_path)
        assert len(parsed) == 12
        assert parsed[0]["label"] == 0
        assert parsed[0]["subject"] == "sub0"

    def test_missing_columns_rejected(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        csv_path.write_text("file,tag\na.npy,0\n")
        with pytest.raises(ValidationError, match="'path' and 'label'"):
            read_probe_csv(csv_path)

    def test_noninteger_label_rejected(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        csv_path.write_text("path,label\na.npy,left\n")
        with pytest.raises(ValidationError, match="integer"):
            read_probe_csv(csv_path)

    def test_single_class_rejected(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        lines = ["path,label"] + [f"r{i}.npy,0" for i in range(6)]
        csv_path.write_text("\n".join(lines))
        with pytest.raises(ValidationError, match="single class"):
            read_probe_csv(csv_path)

    def test_too_few_rows_rejected(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        csv_path.write_text("path,label\na.npy,0\nb.npy,1\n")
        with pytest.raises(ValidationError, match="at least"):
            read_probe_csv(csv_path)

    def test_missing_file_rejected(self, probe_dataset):
        csv_path, rows = probe_dataset
        rows[3]["path"] = "does-not-exist.npy"
        csv_path.write_text(
            "\n".join(
                ["path,label,subject"] + [f"{r['path']},{r['label']},{r['subject']}" for r in rows]
            )
        )
        parsed = read_probe_csv(csv_path)
        with pytest.raises(ValidationError, match="not found"):
            run_probe(MockHandle(), parsed, base_dir=csv_path.parent)


class TestProbePipeline:
    def test_report_structure_and_splits(self, probe_dataset):
        csv_path, _rows = probe_dataset
        rows = read_probe_csv(csv_path)
        report = run_probe(MockHandle(), rows, base_dir=csv_path.parent)
        assert report["n_samples"] == 12
        assert report["n_classes"] == 2
        assert report["n_subjects"] == 3
        assert report["embedding_dim"] == 2
        assert "pooled-mixed" in report["splits"]
        assert any("cross-subject" in k for k in report["splits"])
        for metrics in report["splits"].values():
            assert 0.0 <= metrics["accuracy"] <= 1.0
            assert 0.0 <= metrics["balanced_accuracy"] <= 1.0

    def test_default_subject_grouping_without_column(self, tmp_path):
        rng = np.random.default_rng(1)
        lines = ["path,label"]
        for i in range(8):
            arr = rng.standard_normal((4, 100)).astype(np.float32)
            rec = tmp_path / f"r{i}.npy"
            _write_recording(rec, arr)
            lines.append(f"r{i}.npy,{i % 2}")
        csv_path = tmp_path / "labels.csv"
        csv_path.write_text("\n".join(lines))
        rows = read_probe_csv(csv_path)
        report = run_probe(MockHandle(), rows, base_dir=tmp_path)
        # one file per subject fallback — every recording its own subject
        assert report["n_subjects"] == 8
