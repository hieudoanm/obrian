"""iEEG benchmark tasks — NEMAR nm000182 (Nejedly et al. 2020 multicenter).

Requires ``mne`` (obrian ``models`` extra). Files are BIDS iEEG (BrainVision
``.vhdr/.eeg/.vmrk`` + ``events.tsv``) served over plain HTTPS from
``data.nemar.org``; downloads are cached under ``~/.cache/obrian-bench/nm000182``.

Task: ``ieeg-graphoelements-nm000182`` — graphoelement/artifact classification.
Each run concatenates independent 3 s single-channel clips (5 kHz); every
``events.tsv`` row is one labelled clip. Classes present vary per run
(physiology / pathology / noise / powerline_60hz / …); runs are kept when
they contain at least two of the four core classes.
"""

from __future__ import annotations

import csv
import json
import urllib.request
from pathlib import Path

import numpy as np

from obrian.benchmark.tasks import BenchSample, BenchTask, register_task
from obrian.data.recording import BrainRecording

_DATASET = "nm000182"
_BASE = f"https://data.nemar.org/{_DATASET}/latest"
_CORE_CLASSES = ("physiology", "pathology", "noise", "artifact")
_MAX_RUNS_PER_SUBJECT = 4
_MIN_SAMPLES_PER_CLASS = 30


def _cache_dir() -> Path:
    return Path.home() / ".cache" / "obrian-bench" / _DATASET


def _api(path: str):
    return json.loads(urllib.request.urlopen(f"{_BASE}/{path}", timeout=60).read())


def _download(rel: str, dest_dir: Path) -> Path:
    dest = dest_dir / Path(rel).name
    if not dest.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(f"{_BASE}/{rel}", tmp)
        tmp.replace(dest)
    return dest


def _subjects() -> list[str]:
    return sorted(c["name"] for c in _api("")["children"] if c["name"].startswith("sub-"))


def _ieeg_files(subj: str) -> list[str]:
    try:
        children = _api(f"{subj}/ieeg/")["children"]
    except Exception:
        return []
    runs = sorted(
        c["name"].split("_")[-1].split(".")[0] for c in children if c["name"].endswith("_ieeg.eeg")
    )
    return [f"{subj}/ieeg/{subj}_task-MachineLearningEEG_{r}_ieeg" for r in runs]


def _read_events(path: Path) -> list[tuple[float, float, str]]:
    events = []
    with path.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            events.append((float(row["onset"]), float(row["duration"]), row["trial_type"]))
    return events


def _graphoelement_samples() -> tuple[list[BenchSample], list[str]]:
    import mne

    samples: list[BenchSample] = []
    cache = _cache_dir()
    for subj in _subjects():
        stems = _ieeg_files(subj)[:_MAX_RUNS_PER_SUBJECT]
        for stem in stems:
            # stem = '<sub>/ieeg/<sub>_task-..._run-NNN_ieeg'
            base = Path(stem).name[: -len("_ieeg")]
            rel_dir = str(Path(stem).parent)
            run_dir = cache / subj
            try:
                for ext in ("vhdr", "eeg", "vmrk"):
                    _download(f"{rel_dir}/{base}_ieeg.{ext}", run_dir)
                _download(f"{rel_dir}/{base}_events.tsv", run_dir)
            except Exception:
                continue
            events_path = run_dir / f"{base}_events.tsv"
            events = _read_events(events_path)
            present = {tt for _, _, tt in events} & set(_CORE_CLASSES)
            if len(present) < 2:
                continue
            try:
                raw = mne.io.read_raw_brainvision(
                    run_dir / f"{Path(stem).name}.vhdr",
                    preload=True,
                    verbose="error",
                )
            except Exception:
                continue
            data = raw.get_data().astype(np.float32)
            if data.shape[0] != 1:
                continue  # runs are documented as single-channel
            names = list(raw.ch_names)
            sfreq = float(raw.info["sfreq"])
            n_times = data.shape[1]
            for onset, duration, tt in events:
                if tt not in _CORE_CLASSES:
                    continue
                i0 = int(round(onset * sfreq))
                i1 = min(n_times, i0 + int(duration * sfreq))
                if i1 - i0 < int(1.0 * sfreq):
                    continue
                samples.append(
                    BenchSample(
                        recording=BrainRecording.from_array(
                            data[:, i0:i1],
                            modality="ieeg",
                            sampling_rate=sfreq,
                            channel_names=names,
                            metadata={
                                "bench_task": "ieeg-graphoelements-nm000182",
                                "subject": subj,
                            },
                        ),
                        label=_CORE_CLASSES.index(tt),
                        subject=subj,
                    )
                )
    if not samples:
        raise RuntimeError(
            "ieeg-graphoelements-nm000182 produced no samples — dataset "
            "layout or downloads may have changed"
        )
    return samples, list(_CORE_CLASSES)


register_task(
    BenchTask(
        id="ieeg-graphoelements-nm000182",
        modality="ieeg",
        description=(
            "NEMAR nm000182 (Nejedly 2020): physiology/pathology/noise/artifact "
            "graphoelement classification, 3 s single-channel iEEG clips."
        ),
        n_classes=4,
        class_names=list(_CORE_CLASSES),
        loader=_graphoelement_samples,
        min_samples_per_class=_MIN_SAMPLES_PER_CLASS,
    )
)
