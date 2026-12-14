"""BIDS-aware dataset indexing — discovery and structural validation.

``scan_dataset`` is filename/sidecar-level discovery (not compliance
checking); ``validate_dataset`` runs the structural rule checks.
"""

from obrian_desktop.core.bids.classify import classify
from obrian_desktop.core.bids.entities import entity_key, file_suffix, parse_entities
from obrian_desktop.core.bids.scan import fingerprint, scan_dataset
from obrian_desktop.core.bids.sidecars import dataset_description, participants
from obrian_desktop.core.bids.validate import validate_dataset

__all__ = [
    "classify",
    "dataset_description",
    "entity_key",
    "file_suffix",
    "fingerprint",
    "parse_entities",
    "participants",
    "scan_dataset",
    "validate_dataset",
]
