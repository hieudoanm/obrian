"""BIDS entity parsing — filenames and directory names → structured entities.

Entity order follows the BIDS specification (sub, ses, task, acq, run, …).
This module only *parses*; it does not validate compliance — that lives in
``validate.py``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

#: BIDS entities in canonical filename order (specification order).
ENTITY_ORDER = (
    "sub",
    "ses",
    "task",
    "acq",
    "ce",
    "echo",
    "flip",
    "inv",
    "mt",
    "part",
    "space",
    "recording",
    "run",
    "reconstruction",
)

ENTITY_TOKEN_RE = re.compile(r"([a-z]+-[A-Za-z0-9]+)")
KNOWN_ENTITIES = set(ENTITY_ORDER)

# BIDS datatype directories we recognise for modality attribution.
DATATYPES = {
    "eeg",
    "meg",
    "ieeg",
    "fnirs",
    "fmri",
    "anat",
    "derivatives",
    "beh",
    "coordsystem",
    "code",
    "sourcemodel",
    "microscopy",
    "pet",
    "nirs",
}

#: Filename suffix → (datatype hint, kind, inspectable).
#: ``inspectable`` means OBrian can open it via the SDK/MNE/nibabel path.
SUFFIXES: dict[str, dict[str, Any]] = {
    # EEG / iEEG / MEG / fNIRS — MNE-loadable
    ".fif": {"kind": "signal", "inspectable": True},
    ".edf": {"kind": "signal", "inspectable": True},
    ".bdf": {"kind": "signal", "inspectable": True},
    ".vhdr": {"kind": "signal", "inspectable": True},
    ".set": {"kind": "signal", "inspectable": True},  # EEGLAB (.fdt data pair)
    ".snirf": {"kind": "signal", "inspectable": True},
    ".nir": {"kind": "signal", "inspectable": True},
    ".hdr": {"kind": "signal", "inspectable": True},
    ".npy": {"kind": "signal", "inspectable": True},
    ".npz": {"kind": "signal", "inspectable": True},
    ".cnt": {"kind": "signal", "inspectable": True},  # Neuroscan/ANT
    ".mff": {"kind": "signal", "inspectable": True},  # EGI/Philips directory
    ".lay": {"kind": "signal", "inspectable": True},  # Persyst (+ .dat alongside)
    ".gdf": {"kind": "signal", "inspectable": True},  # GDF (BCI archives)
    ".xdf": {"kind": "signal", "inspectable": True},  # Lab Streaming Layer
    ".nwb": {"kind": "signal", "inspectable": True},  # Neurodata Without Borders
    ".ns6": {"kind": "signal", "inspectable": True},  # Blackrock
    ".nev": {"kind": "signal", "inspectable": True},
    ".plx": {"kind": "signal", "inspectable": True},  # Plexon
    ".ncs": {"kind": "signal", "inspectable": True},  # Neuralynx
    # recognised but not ingestible by the SDK
    ".ds": {"kind": "signal", "inspectable": True},  # CTF MEG directory
    ".con": {"kind": "signal", "inspectable": True},  # KIT
    ".raw": {"kind": "signal", "inspectable": False},
    ".elp": {"kind": "signal", "inspectable": False},
    ".sqd": {"kind": "signal", "inspectable": True},  # KIT
    ".pdf": {"kind": "signal", "inspectable": False},  # BTi/4D
    ".res": {"kind": "signal", "inspectable": False},
    ".mgr": {"kind": "signal", "inspectable": False},
    ".vhdr.bak": {"kind": "signal", "inspectable": False},
    ".vmrk": {"kind": "meta", "inspectable": False},
    ".eeg": {"kind": "meta", "inspectable": False},  # BrainVision data file
    ".fdt": {"kind": "meta", "inspectable": False},  # EEGLAB data file
    # imaging
    ".nii": {"kind": "volume", "inspectable": True},
    ".nii.gz": {"kind": "volume", "inspectable": True},
    ".dtseries.nii": {"kind": "volume", "inspectable": True},
    ".ptseries.nii": {"kind": "volume", "inspectable": True},
    ".gii": {"kind": "surface", "inspectable": True},  # GIFTI surface series
    ".mgz": {"kind": "volume", "inspectable": True},
    # misc sidecars we surface but never "open"
    ".tsv": {"kind": "meta", "inspectable": False},
    ".json": {"kind": "meta", "inspectable": False},
    ".bidsignore": {"kind": "meta", "inspectable": False},
}

#: Extensions that are always metadata/sidecars, never data records.
_META_NAMES = {
    "participants.tsv",
    "dataset_description.json",
    "README",
    "CHANGES",
    "dataset_description.md",
}


def file_suffix(name: str) -> str:
    """Effective suffix — ``.nii.gz`` counts as one suffix."""
    lower = name.lower()
    if lower.endswith(".nii.gz"):
        return ".nii.gz"
    for compound in (
        ".dtseries.nii",
        ".ptseries.nii",
        ".dscalar.nii",
        ".dlabel.nii",
        ".surf.gii",
        ".func.gii",
        ".label.gii",
        ".shape.gii",
    ):
        if lower.endswith(compound):
            return compound
    return Path(name).suffix.lower()


def parse_entities(stem: str) -> dict[str, str]:
    """Extract ``key-value`` entities from a filename stem or dir name."""
    out: dict[str, str] = {}
    for m in ENTITY_TOKEN_RE.finditer(stem):
        key, _, value = m.group(1).partition("-")
        if key in KNOWN_ENTITIES and key not in out:
            out[key] = value
    return out


def entity_key(entities: dict[str, str]) -> str:
    """Canonical ordering key for an entity dict (spec order)."""
    parts = [f"{k}-{entities[k]}" for k in ENTITY_ORDER if k in entities]
    return "_".join(parts)
