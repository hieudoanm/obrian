"""fNIRS benchmark tasks — OpenNeuro ds007554 (N-back detection).

Requires ``mne`` (already an obrian ``models`` extra). Datasets are plain
BIDS on the public OpenNeuro S3 bucket; files are downloaded once into
``~/.cache/obrian-bench/ds007554``.

Task: ``fnirs-nback-ds007554`` — 2-class target vs non-target letter
detection. Each stimulus event (``target``/``trigger`` in events.tsv) yields
one 35 s epoch (GeoNIRS needs >=30 s); hemodynamic responses overlap across the ~1.5 s ISI, which
is inherent to the paradigm and handled by the grouped probe splits.
"""

from __future__ import annotations

import csv
import urllib.request
from pathlib import Path

import numpy as np

from obrian.benchmark.tasks import BenchSample, BenchTask, register_task
from obrian.data.recording import BrainRecording

_DS = "ds007554"
_S3 = f"https://s3.amazonaws.com/openneuro.org/{_DS}"
# 35 s epochs: the strictest fNIRS adapters (GeoNIRS) need >= 30 s of audio
# after resampling to 5 Hz; shorter windows would fail every model.
_EPOCH_SECONDS = 35.0
_SESSIONS = ("ses-01",)  # one session per subject keeps runtime bounded
_MIN_SAMPLES_PER_CLASS = 20


def _cache_dir() -> Path:
    return Path.home() / ".cache" / "obrian-bench" / _DS


def _s3_list(prefix: str) -> list[str]:
    """List object keys under a prefix (paginated S3 list-objects-v2)."""
    keys: list[str] = []
    token = ""
    while True:
        url = (
            f"https://s3.amazonaws.com/openneuro.org/?list-type=2"
            f"&prefix={prefix}&max-keys=1000{token}"
        )
        import xml.etree.ElementTree as ET

        root = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        keys += [el.text for el in root.findall(".//s3:Key", ns)]
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is None or trunc.text != "true":
            return keys
        tok = root.find("s3:NextContinuationToken", ns)
        token = f"&continuation-token={urllib.request.quote(tok.text or '')}"


def _download(rel: str, dest_dir: Path) -> Path:
    dest = dest_dir / Path(rel).name
    if not dest.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(f"{_S3}/{rel}", tmp)
        tmp.replace(dest)
    return dest


def _subjects() -> list[str]:
    keys = _s3_list(f"{_DS}/")
    return sorted({k.split("/")[1] for k in keys if k.startswith(f"{_DS}/sub-")})


def _read_events(path: Path) -> list[tuple[float, str]]:
    events = []
    with path.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            tt = row.get("trial_type", "")
            if tt in ("target", "trigger"):
                events.append((float(row["onset"]), tt))
    return events


def _channel_spec(ch_names: list[str]) -> tuple[list[str], list[str]]:
    """Map mne's 'S1_D1 850' names → ('S1_D1', 'hbo'|'hbr') pairs."""
    names: list[str] = []
    types: list[str] = []
    for ch in ch_names:
        base, _, wl = ch.rpartition(" ")
        chrom = "hbo" if float(wl) >= 800 else "hbr"
        names.append(base)
        types.append(chrom)
    return names, types


def _nback_samples() -> tuple[list[BenchSample], list[str]]:
    import mne

    samples: list[BenchSample] = []
    cache = _cache_dir()
    for subj in _subjects():
        for ses in _SESSIONS:
            rel_dir = f"{subj}/{ses}/nirs"  # _S3 already ends with /ds007554
            prefix = f"{subj}_{ses}_task-nback"
            try:
                snirf = _download(f"{rel_dir}/{prefix}_nirs.snirf", cache / subj / ses)
                events_path = _download(f"{rel_dir}/{prefix}_events.tsv", cache / subj / ses)
            except Exception:
                continue  # subject/session without nback run
            events = _read_events(events_path)
            if not events:
                continue
            raw = mne.io.read_raw_snirf(snirf, preload=True, verbose="error")
            data = raw.get_data().astype(np.float32)
            names, types = _channel_spec(raw.ch_names)
            # MNE chs.loc carries fNIRS source/detector coords — GeoNIRS and
            # MtReNIRS adapters require them for optode geometry.
            positions = [[float(v) if v == v else 0.0 for v in ch["loc"]] for ch in raw.info["chs"]]
            sfreq = float(raw.info["sfreq"])
            n_times = data.shape[1]
            for onset, tt in events:
                i0 = int(round(onset * sfreq))
                i1 = i0 + int(_EPOCH_SECONDS * sfreq)
                if i1 > n_times:
                    continue  # truncated tail epoch — keep all samples uniform
                epoch = data[:, i0:i1]
                samples.append(
                    BenchSample(
                        recording=BrainRecording.from_array(
                            epoch,
                            modality="fnirs",
                            sampling_rate=sfreq,
                            channel_names=names,
                            channel_types=types,
                            channel_positions=positions,
                            metadata={
                                "bench_task": "fnirs-nback-ds007554",
                                "subject": subj,
                                "session": ses,
                            },
                        ),
                        label=1 if tt == "target" else 0,
                        subject=subj,
                    )
                )
    if not samples:
        raise RuntimeError(
            "fnirs-nback-ds007554 produced no samples — dataset layout or "
            "downloads may have changed"
        )
    return samples, ["non_target", "target"]


register_task(
    BenchTask(
        id="fnirs-nback-ds007554",
        modality="fnirs",
        description=(
            "OpenNeuro ds007554 N-back: target vs non-target letter detection, "
            "30 subjects × 3 sessions, 35 s epochs per stimulus event."
        ),
        n_classes=2,
        class_names=("non_target", "target"),
        loader=_nback_samples,
        min_samples_per_class=_MIN_SAMPLES_PER_CLASS,
    )
)
