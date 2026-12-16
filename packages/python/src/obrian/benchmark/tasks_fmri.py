"""fMRI benchmark tasks — Haxby object-viewing (nilearn).

Requires ``nilearn`` + ``nibabel`` (not obrian extras — install alongside
``obrian[benchmark]``). ``fetch_haxby`` downloads ~40 MB of preprocessed
bold.nii.gz + labels.txt per subject into ``~/nilearn_data``; the Schaefer-2018
atlas (~250 MB) is fetched once for parcellation.

Task: ``fmri-haxby-schaefer400`` — 8-class object/category decoding
(bottle/cat/chair/face/house/scissors/scrambledpix/shoe; ``rest`` blocks
dropped).
Each sliding window of ``_WINDOW_TRS`` TRs (TR = 2.5 s) is one sample:
parcellated mean timeseries over Schaefer-400 ROIs, matching the
representation CortexMAE consumes. Windows are labelled by majority
non-rest class — fMRI adapters require >= 16 timepoints, which raw
~9-TR stimulus blocks cannot provide.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from obrian.benchmark.tasks import BenchSample, BenchTask, register_task
from obrian.data.recording import BrainRecording

_CACHE = Path.home() / "nilearn_data"
_DROP_LABELS = {"rest"}
_WINDOW_TRS = 20
_STRIDE_TRS = 10
_MIN_MAJORITY = 8  # window must have >= 8 TRs of the majority class


def _require_nilearn():
    try:
        import nibabel  # noqa: F401
        import nilearn  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "fMRI benchmark tasks require 'nilearn' and 'nibabel'. "
            "Install them with: pip install nilearn"
        ) from e


def _haxby_samples() -> tuple[list[BenchSample], list[str]]:
    _require_nilearn()
    from nilearn import datasets
    from nilearn.maskers import NiftiLabelsMasker

    haxby = datasets.fetch_haxby(data_dir=_CACHE, subjects=None, fetch_stimuli=False, verbose=0)
    atlas = datasets.fetch_atlas_schaefer_2018(
        n_rois=400, yeo_networks=7, resolution_mm=1, data_dir=_CACHE, verbose=0
    )
    masker = NiftiLabelsMasker(labels_img=atlas.maps, t_r=2.5, memory="nilearn_cache")

    class_names: list[str] = []
    samples: list[BenchSample] = []
    for si, (func_path, labels_path) in enumerate(
        zip(haxby["func"], haxby["session_target"], strict=True)
    ):
        subj = f"sub-{si + 1:02d}"
        # labels.txt: '<label> <chunk>' per TR
        rows = [
            line.split() for line in Path(labels_path).read_text().splitlines()[1:] if line.strip()
        ]
        labels = [r[0] for r in rows]
        ts = masker.fit_transform(func_path).T.astype(np.float32)  # (400, n_trs)

        # sliding windows → one sample each, majority-label
        for i in range(0, len(labels) - _WINDOW_TRS + 1, _STRIDE_TRS):
            window = labels[i : i + _WINDOW_TRS]
            counts = Counter(lbl for lbl in window if lbl not in _DROP_LABELS)
            if not counts:
                continue
            lab, n = counts.most_common(1)[0]
            if n < _MIN_MAJORITY:
                continue
            if lab not in class_names:
                class_names.append(lab)
            samples.append(
                BenchSample(
                    recording=BrainRecording.from_array(
                        ts[:, i : i + _WINDOW_TRS],
                        modality="fmri",
                        sampling_rate=1.0 / 2.5,
                        channel_names=[f"schaefer400_roi{k}" for k in range(ts.shape[0])],
                        metadata={"bench_task": "fmri-haxby-schaefer400", "subject": subj},
                    ),
                    label=class_names.index(lab),
                    subject=subj,
                )
            )

    return samples, class_names


register_task(
    BenchTask(
        id="fmri-haxby-schaefer400",
        modality="fmri",
        description=(
            "Haxby object-viewing: 8-category decoding, Schaefer-400 parcellated "
            "TR blocks, 6 subjects (nilearn fetch_haxby)."
        ),
        n_classes=8,
        class_names=(
            "bottle",
            "cat",
            "chair",
            "face",
            "house",
            "scissors",
            "scrambledpix",
            "shoe",
        ),
        loader=_haxby_samples,
        min_samples_per_class=_MIN_MAJORITY,
    )
)
