"""Feature extractor: any scalp EEG recording -> the models' input, exactly the signal chain the models were trained on.

    1. EEG channels only.
    2. Notch at 50 and 60 Hz, band-pass 0.1-75 Hz, resample to 120 Hz (MNE's defaults; cut-offs at or above Nyquist are skipped).
    3. Map onto the 41 sites (configuration_eeg.SITES) by electrode name ("EEG Fp1-REF", "FC3." and "fc3" all match FC3). If fewer than
       5 names match but the recording has 3D electrode positions, spherical-spline interpolation onto the 41 sites instead. BioSemi
       A1-D32 caps are always interpolated.
    4. Sites the recording lacks are zero, and False in `site_mask`. Nothing is filled in: the models were trained with missing sites.
    Output: input_values [B, 41, T] float32 microvolts at 120 Hz, no re-referencing, no scaling (the models scale internally).

Needs `mne`. Accepts an mne Raw, or an array [channels, samples] in MICROVOLTS with ch_names and sampling_rate.
"""
import re

import numpy as np
from transformers import BatchFeature
from transformers.feature_extraction_utils import FeatureExtractionMixin

from .configuration_eeg import SITES


def _clean(n):
    n = str(n).replace("EEG ", "").strip()
    return re.split(r"[-_ ]", n)[0].rstrip(".").lower()


def _unit_sphere(p):
    centre = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0][:3]
    p = p - centre
    return p / np.linalg.norm(p, axis=1, keepdims=True)


class EEGFeatureExtractor(FeatureExtractionMixin):
    model_input_names = ["input_values", "site_mask"]

    def __init__(self, sampling_rate=120, notch=(50.0, 60.0), band=(0.1, 75.0), sites=None, **kwargs):
        super().__init__(**kwargs)
        self.sampling_rate, self.notch, self.band = sampling_rate, list(notch), list(band)
        self.sites = list(sites or SITES)

    # ------------------------------------------------------------------ channel plan
    def _site_positions(self):
        import mne
        pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
        return np.stack([pos[c] for c in self.sites])

    def _spline(self, names, pos):
        from mne.channels.interpolation import _make_interpolation_matrix
        src = np.stack([pos[n] for n in names])
        return _make_interpolation_matrix(_unit_sphere(src), _unit_sphere(self._site_positions())), np.ones(len(self.sites), bool)

    def channel_plan(self, raw):
        """-> (matrix [41, n_channels], site_mask [41]) for an mne Raw holding EEG channels only."""
        import mne
        names = raw.ch_names
        if all(re.fullmatch(r"[A-D]\d+", n) for n in names):
            return self._spline(names, mne.channels.make_standard_montage(f"biosemi{len(names)}").get_positions()["ch_pos"])
        low = {}
        for i, n in enumerate(names):
            low.setdefault(_clean(n), i)
        M, mask = np.zeros((len(self.sites), len(names))), np.zeros(len(self.sites), bool)
        for k, c in enumerate(self.sites):
            i = low.get(c.lower())
            if i is not None:
                M[k, i], mask[k] = 1.0, True
        if mask.sum() < 5:
            pos = raw.get_montage().get_positions()["ch_pos"] if raw.get_montage() is not None else None
            if pos and all(n in pos and np.isfinite(pos[n]).all() for n in names):
                M, mask = self._spline(names, pos)
        return M, mask

    # ------------------------------------------------------------------ one recording
    def _to_raw(self, eeg, ch_names, sampling_rate):
        import mne
        if isinstance(eeg, mne.io.BaseRaw):
            return eeg.copy().load_data().pick("eeg")
        x = np.asarray(eeg, dtype=np.float64)
        if ch_names is None or sampling_rate is None:
            raise ValueError("an array input needs ch_names and sampling_rate (and must be in microvolts)")
        if x.shape[0] != len(ch_names):
            raise ValueError(f"array is [channels, samples]: got {x.shape} for {len(ch_names)} channel names")
        info = mne.create_info(list(ch_names), float(sampling_rate), "eeg")
        return mne.io.RawArray(x * 1e-6, info, verbose="ERROR")

    def process(self, eeg, ch_names=None, sampling_rate=None, already_preprocessed=False):
        """One recording -> (input_values [41, T] float32 microvolts @ 120 Hz, site_mask [41] bool).
        already_preprocessed=True: `eeg` is already [41, T] microvolts at 120 Hz in SITES order (missing sites zero)."""
        if already_preprocessed:
            x = np.asarray(eeg, dtype=np.float32)
            assert x.shape[0] == len(self.sites), x.shape
            return x, np.abs(x).sum(1) > 0
        import mne
        raw = self._to_raw(eeg, ch_names, sampling_rate)
        with mne.utils.use_log_level("ERROR"):
            M, mask = self.channel_plan(raw)
            nyq = raw.info["sfreq"] / 2
            notch = [f for f in self.notch if f < nyq]
            if notch:
                raw.notch_filter(notch, n_jobs=1)
            raw.filter(self.band[0], self.band[1] if self.band[1] < nyq else None, n_jobs=1)
            raw.resample(self.sampling_rate, n_jobs=1)
        out = M @ (raw.get_data() * 1e6)
        out[~mask] = 0.0
        return out.astype(np.float32), mask

    def __call__(self, eeg, ch_names=None, sampling_rate=None, already_preprocessed=False, return_tensors=None, **kwargs):
        """eeg: an mne Raw, an array [channels, samples] in microvolts, or a list of either (one recording each; they must give the
        same length after resampling, e.g. equal-length windows). -> BatchFeature(input_values [B, 41, T], site_mask [B, 41])."""
        items = eeg if isinstance(eeg, (list, tuple)) else [eeg]
        xs, ms = zip(*(self.process(e, ch_names, sampling_rate, already_preprocessed) for e in items))
        if len({x.shape[-1] for x in xs}) > 1:
            raise ValueError(f"recordings differ in length after resampling: {sorted({x.shape[-1] for x in xs})}; cut equal windows first")
        return BatchFeature({"input_values": np.stack(xs), "site_mask": np.stack(ms)}, tensor_type=return_tensors)
