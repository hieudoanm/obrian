"""fMRI benchmark tasks — Haxby object-viewing (nilearn).

Requires ``nilearn`` + ``nibabel`` (not obrian extras — install alongside
``obrian[benchmark]``). ``fetch_haxby`` downloads ~40 MB of preprocessed
bold.nii.gz + labels.txt per subject into ``~/nilearn_data``; the Schaefer-2018
atlas (~250 MB) is fetched once for parcellation.

Task: ``fmri-haxby-schaefer400`` — 8-class object/category decoding
(bottle/cat/chair/face/house/scissors/scrambledpix/shoe; ``rest`` blocks
dropped).
Each contiguous block of same-label TRs (TR = 2.5 s) is one sample:
parcellated mean timeseries over Schaefer-400 ROIs, matching the
representation CortexMAE consumes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from obrian.benchmark.tasks import BenchSample, BenchTask, register_task
from obrian.data.recording import BrainRecording

_CACHE = Path.home() / "nilearn_data"
_DROP_LABELS = {"rest"}
_MIN_BLOCK_TRS = 3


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

    haxby = datasets.fetch_haxby(
        data_dir=_CACHE, subjects=list(range(12)), fetch_stimuli=False, verbose=0
    )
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

        # contiguous same-label blocks → one sample each
        i = 0
        while i < len(labels):
            lab = labels[i]
            j = i
            while j < len(labels) and labels[j] == lab:
                j += 1
            n_trs = j - i
            if lab not in _DROP_LABELS and n_trs >= _MIN_BLOCK_TRS:
                if lab not in class_names:
                    class_names.append(lab)
                samples.append(
                    BenchSample(
                        recording=BrainRecording.from_array(
                            ts[:, i:j],
                            modality="fmri",
                            sampling_rate=1.0 / 2.5,
                            channel_names=[f"schaefer400_roi{k}" for k in range(ts.shape[0])],
                            metadata={"bench_task": "fmri-haxby-schaefer400", "subject": subj},
                        ),
                        label=class_names.index(lab),
                        subject=subj,
                    )
                )
            i = j

    return samples, class_names


register_task(
    BenchTask(
        id="fmri-haxby-schaefer400",
        modality="fmri",
        description=(
            "Haxby object-viewing: 8-category decoding, Schaefer-400 parcellated "
            "TR blocks, 12 subjects (nilearn fetch_haxby)."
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
        min_samples_per_class=_MIN_BLOCK_TRS,
    )
)
