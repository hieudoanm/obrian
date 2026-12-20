"""MEG benchmark tasks — OpenNeuro ds006035 (somatomotor, Elekta Neuromag).

Requires ``mne`` (obrian ``models`` extra). Files are BIDS MEG ``.fif`` +
``events.tsv`` served over plain HTTPS from the OpenNeuro S3 bucket; downloads
are cached under ``~/.cache/obrian-bench/ds006035``.

Task: ``meg-somatomotor-ds006035`` — somatosensory stimulation vs finger
movement classification. Each event becomes a 1 s epoch (-0.1 s to +0.9 s
around onset) resampled to 250 Hz; 5 subjects x up to 2 runs x 3 runs are
used, capped per class to keep the benchmark tractable on CPU.
"""

from __future__ import annotations

import csv
from pathlib import Path

from obrian.benchmark.tasks import BenchSample, BenchTask, register_task
from obrian.data.recording import BrainRecording

_DATASET = "ds006035"
_BASE = f"https://s3.amazonaws.com/openneuro.org/{_DATASET}"
_SUBJECTS = ("sub-sm04", "sub-sm06", "sub-sm07", "sub-sm09", "sub-sm12")
_CLASSES = ("somatosensory", "finger")
_MAX_RUNS_PER_SUBJECT = 2
_MAX_SAMPLES_PER_CLASS_PER_RUN = 60
_TMIN, _TMAX = -0.1, 0.9
_TARGET_SFREQ = 250.0


def _cache_dir() -> Path:
    return Path.home() / ".cache" / "obrian-bench" / _DATASET


def _download(rel: str) -> Path:
    dest = _cache_dir() / rel
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        import urllib.request

        urllib.request.urlretrieve(f"{_BASE}/{rel}", tmp)
        tmp.replace(dest)
    return dest


def _run_files(subj: str) -> list[str]:
    """Return meg stems (path without extension) for up to N runs."""
    stems = []
    for run in (1, 2, 3):
        stem = f"{subj}/ses-meeg/meg/{subj}_ses-meeg_task-somatomotor_run-{run}"
        stems.append(stem)
    return stems[:_MAX_RUNS_PER_SUBJECT]


def _read_events(path: Path) -> list[tuple[float, str]]:
    events = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            tt = (row.get("trial_type") or "").strip().lower()
            if tt in _CLASSES:
                events.append((float(row["onset"]), tt))
    return events


def _somatomotor_samples() -> tuple[list[BenchSample], list[str]]:
    import mne

    samples: list[BenchSample] = []
    for subj in _SUBJECTS:
        for stem in _run_files(subj):
            try:
                fif = _download(f"{stem}_meg.fif")
                events_path = _download(f"{stem}_events.tsv")
            except Exception:
                continue
            events = _read_events(events_path)
            if not events:
                continue
            try:
                raw = mne.io.read_raw_fif(fif, preload=True, verbose="error")
                raw.resample(_TARGET_SFREQ, verbose="error")
            except Exception:
                continue
            counts = {c: 0 for c in _CLASSES}
            for onset, tt in events:
                if counts[tt] >= _MAX_SAMPLES_PER_CLASS_PER_RUN:
                    continue
                tmin, tmax = onset + _TMIN, onset + _TMAX
                if tmin < raw.times[0] or tmax > raw.times[-1]:
                    continue
                try:
                    epoch_raw = raw.copy().crop(tmin, tmax, include_tmax=False)
                    rec = BrainRecording.from_mne(epoch_raw, modality="meg")
                except Exception:
                    continue
                counts[tt] += 1
                samples.append(
                    BenchSample(
                        recording=rec,
                        label=_CLASSES.index(tt),
                        subject=subj,
                    )
                )
    if not samples:
        raise RuntimeError(
            "meg-somatomotor-ds006035 produced no samples — dataset layout "
            "or downloads may have changed"
        )
    return samples, list(_CLASSES)


register_task(
    BenchTask(
        id="meg-somatomotor-ds006035",
        modality="meg",
        description=(
            "OpenNeuro ds006035 (somatomotor, Elekta Neuromag): "
            "somatosensory stimulation vs finger movement, 1 s epochs."
        ),
        n_classes=2,
        class_names=list(_CLASSES),
        loader=_somatomotor_samples,
        min_samples_per_class=50,
    )
)
