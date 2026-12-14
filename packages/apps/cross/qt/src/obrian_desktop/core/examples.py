"""Seed the recording library with clearly-labelled synthetic examples.

Runs once per install (``DesktopSettings.examples_seeded``). Files live under
``<obrian root>/desktop/examples/`` — the SDK loads them like any .npy +
sidecar recording. Signals are deterministic synthetic EEG, not real data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from obrian_desktop.core.state import DesktopState

_SFREQ = 256.0
_N_TIMES = 1024  # 4 s
_CHANNELS = ["Fp1", "Fp2", "C3", "C4", "O1", "O2", "T7", "T8"]

# (filename, label freq Hz, description baked into channel data)
_EXAMPLES = [
    ("example_alpha_8ch.npy", 10.0, "alpha"),
    ("example_beta_8ch.npy", 20.0, "beta"),
    ("example_broadband_noise.npy", None, "broadband noise"),
]


def _make_signal(rng: np.random.Generator, freq: float | None) -> np.ndarray:
    t = np.arange(_N_TIMES) / _SFREQ
    noise = 0.15 * rng.standard_normal(_N_TIMES)
    if freq is None:
        return noise
    # Oscillation amplitude-modulated so the trace looks like real EEG bursts.
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 0.25 * t)
    osc = np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))
    return osc * env + noise


def _generate(examples_dir: Path) -> list[Path]:
    examples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20251212)
    paths: list[Path] = []
    for name, freq, _label in _EXAMPLES:
        data = np.stack([_make_signal(rng, freq) for _ in _CHANNELS])
        data = (data * 20e-6).astype(np.float32)  # ~20 µV scale, volts
        path = examples_dir / name
        np.save(path, data)
        sidecar = {
            "sampling_rate": _SFREQ,
            "modality": "eeg",
            "units": "V",
            "channel_names": _CHANNELS,
        }
        path.with_name(path.name + ".json").write_text(json.dumps(sidecar, indent=2))
        paths.append(path)
    return paths


def seed_example_recordings(state: DesktopState) -> int:
    """Create + register example recordings once. Returns count added."""
    if state.settings.examples_seeded:
        return 0
    examples_dir = state.root_dir / "examples"
    paths = _generate(examples_dir)
    for p in paths:
        state.add_recording(p, modality="eeg")
    state.update_settings(examples_seeded=True)
    return len(paths)
