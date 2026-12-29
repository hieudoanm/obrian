"""Brain visualisations — scalp topomaps and inflated-cortex figures.

MNE-backed signal files only (``.fif/.edf/.bdf/.vhdr/.snirf/.nir/.hdr``):

- **Topomap** — the dominant positioned channel type (EEG preferred, then
  MEG grad/mag, then iEEG) interpolated onto the head sphere at several
  latencies; bad channels stay marked.
- **Cortex** — ``mne.viz.Brain`` renders the fsaverage inflated surface with
  sensor locations overlaid. Needs the ``pyvistaqt`` backend and a cached
  fsaverage template — both checked first, so nothing is auto-downloaded
  and the figure is simply absent when unavailable.

Everything degrades silently: missing MNE, montage or template yields no
figures, never an error.
"""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path
from typing import Any

from obrian_desktop.core.viz.util import fig_b64, fsaverage_dir, mpl

_N_LATENCIES = 6
_HALF_WINDOW_S = 0.05


def brain_figures(path: str | Path) -> list[dict[str, Any]]:
    """Topomap + cortex figures for an MNE recording. Never raises."""
    figs: list[dict[str, Any]] = []
    for builder in (_topomap_fig, _cortical_fig):
        try:
            fig = builder(path)
        except Exception:
            fig = None
        if fig is not None:
            figs.append(fig)
    return figs


# -- topomap ---------------------------------------------------------------------


def _topomap_fig(path: str | Path) -> dict[str, Any] | None:
    import mne
    import numpy as np

    raw = mne.io.read_raw(path, preload=False, verbose="ERROR")
    try:
        sfreq = float(raw.info["sfreq"])
        duration = float(raw.times[-1]) if raw.n_times else 0.0
        if duration <= 0 or not raw.info["chs"]:
            return None
        ctype, idx = _dominant_type(raw.info)
        if idx is None or len(idx) < 3:
            return None
        info = mne.pick_info(raw.info, idx)
        half = max(1, int(round(_HALF_WINDOW_S * sfreq)))
        lats = np.linspace(duration * 0.1, duration * 0.9, _N_LATENCIES)
        vectors = []
        for t in lats:
            c = int(round(t * sfreq))
            start, stop = max(0, c - half), min(raw.n_times, c + half + 1)
            seg = raw.get_data(picks=idx, start=start, stop=stop)
            vectors.append(seg.mean(axis=1))
        data = np.asarray(vectors).T  # (n_chan, n_lat)
        vabs = float(np.nanmax(np.abs(data))) or 1.0
        vlim = (-vabs, vabs)

        plt = mpl()
        fig, axes = plt.subplots(
            1, _N_LATENCIES, figsize=(2.1 * _N_LATENCIES, 2.6), subplot_kw={"aspect": "equal"}
        )
        axes = np.atleast_1d(axes)
        for ax, vec, t in zip(axes, data.T, lats, strict=True):
            mne.viz.plot_topomap(
                vec,
                info,
                ch_type=ctype,
                axes=ax,
                show=False,
                outlines="head",
                vlim=vlim,
            )
            ax.set_title(f"{t:.1f} s", fontsize=8)
        fig.suptitle(f"Topomap — {ctype} ({len(idx)} channels)", fontsize=10)
        fig.tight_layout()
        png = fig_b64(fig)
        plt.close(fig)
        return {"title": "Topomap", "png_b64": png}
    finally:
        raw.close()


def _dominant_type(info: Any) -> tuple[str | None, list[int] | None]:
    """Pick the positioned channel type with the most channels."""
    import mne
    import numpy as np
    from mne.io.constants import FIFF

    def positioned(i: int) -> bool:
        return bool(np.any(info["chs"][i]["loc"][:3] != 0))

    candidates: list[tuple[str, list[int]]] = []
    for ctype in ("eeg", "seeg", "ecog"):
        idx = [i for i in mne.pick_types(info, **{ctype: True}) if positioned(i)]
        if idx:
            candidates.append((ctype, idx))
    meg = [i for i in mne.pick_types(info, meg=True) if positioned(i)]
    for unit, ctype in ((FIFF.FIFF_UNIT_T_M, "grad"), (FIFF.FIFF_UNIT_T, "mag")):
        idx = [i for i in meg if info["chs"][i]["unit"] == unit]
        if idx:
            candidates.append((ctype, idx))
    if not candidates:
        return None, None
    return max(candidates, key=lambda c: len(c[1]))


# -- cortex ------------------------------------------------------------------------


def _cortical_fig(path: str | Path) -> dict[str, Any] | None:
    if (
        importlib.util.find_spec("pyvista") is None
        or importlib.util.find_spec("pyvistaqt") is None
        or fsaverage_dir() is None
    ):
        return None

    import mne
    import mne.viz

    raw = mne.io.read_raw(path, preload=False, verbose="ERROR")
    try:
        brain = mne.viz.Brain(
            "fsaverage",
            hemi="split",
            surf="inflated",
            views="lateral",
            background="white",
            foreground="black",
            size=900,
            show=False,
        )
        tmp_path = None
        try:
            trans = raw.info["dev_head_t"]
            if trans is not None:
                brain.add_sensors(raw.info, trans)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp_path = tmp.name
            brain.save_image(tmp_path)
            png_b64 = _png_file_b64(tmp_path)
        finally:
            brain.close()
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)
        if not png_b64:
            return None
        return {"title": "Cortical surface", "png_b64": png_b64}
    finally:
        raw.close()


def _png_file_b64(path: str) -> str | None:
    import base64

    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    return base64.b64encode(data).decode("ascii") if data else None
