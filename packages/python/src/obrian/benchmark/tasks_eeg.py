"""MOABB-backed EEG benchmark tasks.

Requires the optional ``moabb`` package (not part of any obrian extra —
install it alongside ``obrian[benchmark]``). Dataset downloads are handled by
MOABB/NEMAR on first use and cached under ``~/moabb_data``.

Tasks use ``paradigm.get_data(..., return_epochs=True)`` so channel names and
sampling rate come straight from the MNE ``Epochs.info`` — adapters get a
properly named ``BrainRecording`` rather than anonymous arrays.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from obrian.benchmark.tasks import BenchSample, BenchTask, register_task
from obrian.data.recording import BrainRecording

if TYPE_CHECKING:
    pass


def _require_moabb() -> None:
    try:
        import moabb  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "EEG benchmark tasks require the 'moabb' package. Install it with: pip install moabb"
        ) from e


def _samples_from_moabb(
    paradigm_name: str,
    dataset_id: str,
    max_subjects: int | None = None,
) -> tuple[list[BenchSample], list[str]]:
    """Load a MOABB dataset through its paradigm and return labelled trials.

    ``max_subjects`` caps the cohort for datasets whose raw downloads are too
    large for CI runners (e.g. Zhou2020 is ~77 GB across 20 subjects); only
    the first N subjects are fetched.
    """
    _require_moabb()
    import moabb.datasets as mds
    import moabb.paradigms as mpd

    paradigm = getattr(mpd, paradigm_name)()
    dataset = getattr(mds, dataset_id)()
    subjects = list(dataset.subject_list)[:max_subjects] if max_subjects is not None else None
    epochs, y, meta = paradigm.get_data(dataset=dataset, subjects=subjects, return_epochs=True)

    channel_names = [ch["ch_name"] for ch in epochs.info["chs"]]
    sfreq = float(epochs.info["sfreq"])
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)

    subjects = (
        meta["subject"].astype(str).to_numpy()
        if "subject" in meta.columns
        else np.array([str(i) for i in range(len(data))])
    )
    raw_labels = np.asarray(y)
    class_names = [str(c) for c in sorted(set(raw_labels.tolist()), key=str)]
    label_map = {c: i for i, c in enumerate(class_names)}
    labels = np.array([label_map[str(v)] for v in raw_labels])

    samples: list[BenchSample] = []
    for i in range(len(data)):
        samples.append(
            BenchSample(
                recording=BrainRecording.from_array(
                    data[i],
                    modality="eeg",
                    sampling_rate=sfreq,
                    channel_names=channel_names,
                    metadata={"bench_task": dataset_id, "subject": str(subjects[i])},
                ),
                label=int(labels[i]),
                subject=str(subjects[i]),
            )
        )

    return samples, class_names


def _bnci2014_001_mi() -> tuple[list[BenchSample], list[str]]:
    return _samples_from_moabb("MotorImagery", "BNCI2014_001")


def _zhou2016_mi() -> tuple[list[BenchSample], list[str]]:
    return _samples_from_moabb("MotorImagery", "Zhou2016")


def _alex_mi() -> tuple[list[BenchSample], list[str]]:
    return _samples_from_moabb("MotorImagery", "AlexMI")


def _bnci2014001_p300() -> tuple[list[BenchSample], list[str]]:
    return _samples_from_moabb("P300", "BNCI2014_009")


def _kaya2018_mi() -> tuple[list[BenchSample], list[str]]:
    return _samples_from_moabb("MotorImagery", "Kaya2018")


def _grossewentrup2009_mi() -> tuple[list[BenchSample], list[str]]:
    return _samples_from_moabb("MotorImagery", "GrosseWentrup2009")


def _weibo2014_mi() -> tuple[list[BenchSample], list[str]]:
    return _samples_from_moabb("MotorImagery", "Weibo2014")


def _zhou2020_mi() -> tuple[list[BenchSample], list[str]]:
    # ~3.9 GB/subject raw — cap at 3 subjects (~12 GB) for CI runners.
    return _samples_from_moabb("MotorImagery", "Zhou2020", max_subjects=3)


def _epflp300() -> tuple[list[BenchSample], list[str]]:
    # 2048 Hz continuous recordings are heavy — cap at 4 of 8 subjects.
    return _samples_from_moabb("P300", "EPFLP300", max_subjects=4)


def _nakanishi2015_ssvep() -> tuple[list[BenchSample], list[str]]:
    return _samples_from_moabb("SSVEP", "Nakanishi2015")


def _wang2016_ssvep() -> tuple[list[BenchSample], list[str]]:
    return _samples_from_moabb("SSVEP", "Wang2016")


register_task(
    BenchTask(
        id="eeg-bnci2014-001-mi",
        modality="eeg",
        description="BNCI2014-001 (BCI Competition IV-2a): 4-class motor imagery, 9 subjects.",
        n_classes=4,
        class_names=("left_hand", "right_hand", "feet", "tongue"),
        loader=_bnci2014_001_mi,
    )
)

register_task(
    BenchTask(
        id="eeg-zhou2016-mi",
        modality="eeg",
        description="Zhou2016: 3-class motor imagery, 4 subjects, 14 channels.",
        n_classes=3,
        class_names=("left_hand", "right_hand", "feet"),
        loader=_zhou2016_mi,
    )
)

register_task(
    BenchTask(
        id="eeg-alex-mi",
        modality="eeg",
        description="AlexMI: 5-class motor imagery, 8 subjects.",
        n_classes=5,
        class_names=("left_hand", "right_hand", "feet", "tongue", "rest"),
        loader=_alex_mi,
    )
)

register_task(
    BenchTask(
        id="eeg-bnci2014-009-p300",
        modality="eeg",
        description="BNCI2014-009 (BCI Competition IV-2b): P300 oddball, 9 subjects.",
        n_classes=2,
        class_names=("non_target", "target"),
        loader=_bnci2014001_p300,
    )
)

register_task(
    BenchTask(
        id="eeg-kaya2018-mi",
        modality="eeg",
        description="Kaya2018: 3-class motor imagery (left/right/rest), 19 channels, 7 subjects.",
        n_classes=3,
        class_names=("left_hand", "right_hand", "rest"),
        loader=_kaya2018_mi,
    )
)

register_task(
    BenchTask(
        id="eeg-grossewentrup2009-mi",
        modality="eeg",
        description="GrosseWentrup2009 (Munich): 2-class motor imagery, 128 channels, 10 subjects.",
        n_classes=2,
        class_names=("left_hand", "right_hand"),
        loader=_grossewentrup2009_mi,
    )
)

register_task(
    BenchTask(
        id="eeg-weibo2014-mi",
        modality="eeg",
        description="Weibo2014: 7-class motor imagery, 60 channels, 10 subjects.",
        n_classes=7,
        class_names=tuple(f"class_{i}" for i in range(7)),
        loader=_weibo2014_mi,
    )
)

register_task(
    BenchTask(
        id="eeg-zhou2020-mi",
        modality="eeg",
        description="Zhou2020: 4-class motor imagery, 26 channels, 20 subjects, 7 sessions.",
        n_classes=4,
        class_names=tuple(f"class_{i}" for i in range(4)),
        loader=_zhou2020_mi,
    )
)

register_task(
    BenchTask(
        id="eeg-epflp300",
        modality="eeg",
        description="EPFLP300 (Hoffmann 2008): P300 oddball, 32 channels, 8 subjects.",
        n_classes=2,
        class_names=("non_target", "target"),
        loader=_epflp300,
    )
)

register_task(
    BenchTask(
        id="eeg-nakanishi2015-ssvep",
        modality="eeg",
        description="Nakanishi2015: 12-class SSVEP, 8 channels, 9 subjects.",
        n_classes=12,
        class_names=tuple(f"freq_{i}" for i in range(12)),
        loader=_nakanishi2015_ssvep,
    )
)

register_task(
    BenchTask(
        id="eeg-wang2016-ssvep",
        modality="eeg",
        description="Wang2016: 40-class SSVEP, 64 channels, 34 subjects.",
        n_classes=40,
        class_names=tuple(f"freq_{i}" for i in range(40)),
        loader=_wang2016_ssvep,
    )
)
