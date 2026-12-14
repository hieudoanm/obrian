"""Utility functions vendored verbatim from DL4mHealth/LEAD (CC BY-NC-SA 4.0).

``get_eeg_coords_from_montage`` comes from ``utils/tools.py`` and
``bandpass_filter_func`` from ``data_provider/uea.py`` — copied unmodified;
the surrounding training helpers are not needed at inference.
"""

import mne
import numpy as np


def get_eeg_coords_from_montage(channel_names, montage_name="standard_1005"):
    """Return MNE montage coordinates for channel names with clear validation."""
    if not montage_name:
        raise ValueError("MONTAGE is missing from meta.json.")
    if not channel_names:
        raise ValueError("CHANNELS is missing or empty in meta.json.")

    try:
        montage = mne.channels.make_standard_montage(montage_name)
    except Exception as exc:
        raise ValueError(
            f"Unknown or unsupported MNE montage '{montage_name}'."
        ) from exc

    pos_dict = montage.get_positions()["ch_pos"]
    name_map = {name.lower(): name for name in pos_dict.keys()}

    missing = [name for name in channel_names if name.lower() not in name_map]
    if missing:
        raise ValueError(
            f"Channels {missing} were not found in montage '{montage_name}'. "
            f"Check meta.json CHANNELS/MONTAGE spelling."
        )

    coords = np.zeros((len(channel_names), 3), dtype=np.float32)
    for i, ch_name in enumerate(channel_names):
        coords[i] = pos_dict[name_map[ch_name.lower()]]
    return coords



def bandpass_filter_func(signal, fs, lowcut, highcut):
    # length of signal
    fft_len = signal.shape[1]
    # FFT
    fft_spectrum = np.fft.rfft(signal, n=fft_len, axis=1)
    # get frequency bins
    freqs = np.fft.rfftfreq(fft_len, d=1/fs)
    # create mask for freqs
    mask = (freqs >= lowcut) & (freqs <= highcut)
    # expand mask to match fft_spectrum dimensions
    mask = mask[:, np.newaxis]  # Adjust mask shape if necessary
    # apply mask
    fft_spectrum = fft_spectrum * mask
    # IFFT
    filtered_signal = np.fft.irfft(fft_spectrum, n=fft_len, axis=1)

    return filtered_signal
