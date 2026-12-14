"""BrainDataset: lazy collection of recordings.

A dataset stores *references* (paths + sidecar metadata), not loaded data.
Recordings are parsed on access via ``obrian.data.formats.load_recording``.

Sidecar convention: ``<file>.json`` next to a recording may carry dataset
keys (``subject``, ``session``, ``labels``, ``metadata``) alongside the
channel keys understood by the NumPy loader. Subject/session are NEVER
inferred from filenames — they must come from the sidecar or ``ids``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from obrian.core.exceptions import DatasetError, RecordingFormatError, ValidationError
from obrian.data.recording import BrainRecording

_SUPPORTED_SUFFIXES = {".npy", ".npz", ".fif", ".edf", ".bdf", ".vhdr", ".snirf", ".nir", ".hdr"}

# Neuroimaging formats the loader recognises but cannot ingest — surfaced as
# "skipped" rather than silently ignored. Matched against the full file name
# because compound extensions (``.nii.gz``) are invisible to ``Path.suffix``.
# NIfTI volumes and CIFTI dense time series ARE supported (nifti extra);
# surface/dscalar formats remain outside the ingestion layer.
_UNSUPPORTED_NEUROIMAGING_SUFFIXES = (
    ".gii",
    ".mgz",
    ".dscalar.nii",
)


def _has_any_suffix(path: Path, suffixes: tuple[str, ...]) -> bool:
    name = path.name.lower()
    return any(name.endswith(s) for s in suffixes)


def _matches(path: Path, pattern: str, root: Path | None) -> bool:
    import fnmatch

    if fnmatch.fnmatch(path.name, pattern):
        return True
    if root is not None:
        try:
            return fnmatch.fnmatch(path.relative_to(root).as_posix(), pattern)
        except ValueError:
            return False
    return False


@dataclass
class DatasetEntry:
    """One recording slot in a dataset — metadata only, data stays on disk."""

    path: Path
    recording_id: str
    modality: str | None = None
    subject: str | None = None
    session: str | None = None
    labels: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class BrainDataset:
    """Ordered, lazy collection of recordings."""

    def __init__(self, entries: list[DatasetEntry], *, source: str | None = None) -> None:
        self._entries = list(entries)
        self._source = source
        self._skipped: list[str] = []

    # -- constructors ---------------------------------------------------------

    @classmethod
    def from_directory(
        cls,
        path: str | Path,
        *,
        recursive: bool = True,
        pattern: str | None = None,
    ) -> BrainDataset:
        """Scan a directory for supported recording files (sorted, deterministic).

        Unsupported/neuroimaging-only files are skipped and reported in
        ``dataset.metadata["skipped"]``.
        """
        root = Path(path).expanduser().resolve()
        if not root.is_dir():
            raise ValidationError(f"Not a directory: {root}")
        iterator = root.rglob("*") if recursive else root.iterdir()
        all_files = sorted(p for p in iterator if p.is_file())
        files = [p for p in all_files if cls._is_candidate(p, pattern, root)]
        skipped = [
            p.name
            for p in all_files
            if _has_any_suffix(p, _UNSUPPORTED_NEUROIMAGING_SUFFIXES)
            or (pattern is not None and _matches(p, pattern, root) and p not in files)
        ]
        entries = [cls._entry_for(p, root) for p in files]
        ds = cls(entries, source=str(root))
        ds._skipped = skipped
        return ds

    @classmethod
    def from_files(
        cls,
        files: list[str | Path],
        *,
        ids: list[str] | None = None,
    ) -> BrainDataset:
        """Build a dataset from an explicit file list (order preserved)."""
        if ids is not None and len(ids) != len(files):
            raise ValidationError(f"ids has {len(ids)} entries but files has {len(files)}.")
        paths = [Path(f).expanduser() for f in files]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise ValidationError(f"Recording files not found: {missing}")
        entries = [
            cls._entry_for(p, None, recording_id=ids[i] if ids else None)
            for i, p in enumerate(paths)
        ]
        return cls(entries, source=None)

    @classmethod
    def from_bids(cls, path: str | Path) -> BrainDataset:
        """Build a dataset from a BIDS dataset root via MNE-BIDS.

        Requires the ``bids`` extra (``mne-bids``). File discovery uses
        ``mne_bids.find_matching_paths`` — OBrian does not reimplement BIDS
        parsing. Entries carry ``subject``/``session``/``task``/``run`` from
        the BIDS entities; modality comes from the datatype directory
        (``eeg``, ``meg``, ``ieeg``, ``fnirs``). Only suffixes the recording
        loaders support are included; everything else is reported in
        ``dataset.metadata["skipped"]``.
        """
        root = Path(path).expanduser()
        if not root.is_dir():
            raise DatasetError(f"Not a BIDS dataset directory: {root}")
        try:
            from mne_bids import find_matching_paths
        except ImportError as e:
            raise DatasetError(
                "BIDS datasets require MNE-BIDS. Install with: "
                "pip install 'obrian[bids]' (or 'mne-bids' directly)."
            ) from e
        datatype_modality = {"eeg": "eeg", "meg": "meg", "ieeg": "ieeg", "fnirs": "fnirs"}
        entries: list[DatasetEntry] = []
        skipped: list[str] = []
        for datatype, modality in datatype_modality.items():
            try:
                paths = find_matching_paths(root, datatypes=[datatype])
            except Exception:
                continue  # datatype absent or unreadable — not an error
            for bp in sorted(paths, key=str):
                name = str(bp).lower()
                if not any(name.endswith(sfx) for sfx in _SUPPORTED_SUFFIXES):
                    skipped.append(bp.name)
                    continue
                fpath = Path(bp)
                rel = fpath.relative_to(root).as_posix() if fpath.is_relative_to(root) else bp.name
                entries.append(
                    DatasetEntry(
                        path=fpath,
                        recording_id=rel,
                        modality=modality,
                        subject=getattr(bp, "subject", None),
                        session=getattr(bp, "session", None),
                        metadata={
                            "bids": {
                                "task": getattr(bp, "task", None),
                                "run": getattr(bp, "run", None),
                                "acquisition": getattr(bp, "acquisition", None),
                                "datatype": datatype,
                            }
                        },
                    )
                )
        if not entries:
            raise DatasetError(
                f"No supported recordings found under {root}. "
                "BIDS datasets need eeg/meg/ieeg/fnirs files in a supported format."
            )
        ds = cls(entries, source=str(root))
        ds._skipped = skipped
        return ds

    # -- manifest persistence ----------------------------------------------------

    def save_manifest(self, path: str | Path) -> Path:
        """Write a JSON manifest of entries (paths + metadata, no data).

        Paths are stored as given — relative paths stay relative to the
        manifest location's author, absolute paths stay absolute. Reload with
        :meth:`from_manifest`.
        """
        out = Path(path)
        payload = {
            "format": "obrian-dataset",
            "format_version": 1,
            "source": self._source,
            "skipped": list(self._skipped),
            "entries": [
                {
                    "path": str(e.path),
                    "recording_id": e.recording_id,
                    "modality": e.modality,
                    "subject": e.subject,
                    "session": e.session,
                    "labels": e.labels,
                    "metadata": e.metadata,
                }
                for e in self._entries
            ],
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2))
        return out

    @classmethod
    def from_manifest(cls, path: str | Path) -> BrainDataset:
        """Reload a dataset written by :meth:`save_manifest`."""
        p = Path(path)
        try:
            payload = json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise DatasetError(f"Invalid dataset manifest '{p}': {e}") from e
        if payload.get("format") != "obrian-dataset":
            raise DatasetError(f"'{p}' is not an obrian-dataset manifest.")
        base = p.parent
        entries = []
        for item in payload.get("entries", []):
            raw = Path(item["path"])
            # Relative paths resolve against the manifest's directory.
            fpath = raw if raw.is_absolute() else (base / raw)
            if not fpath.is_file():
                raise DatasetError(
                    f"Manifest entry '{item.get('recording_id')}' points to missing file '{fpath}'."
                )
            entries.append(
                DatasetEntry(
                    path=fpath,
                    recording_id=item["recording_id"],
                    modality=item.get("modality"),
                    subject=item.get("subject"),
                    session=item.get("session"),
                    labels=dict(item.get("labels") or {}),
                    metadata=dict(item.get("metadata") or {}),
                )
            )
        ds = cls(entries, source=payload.get("source"))
        ds._skipped = list(payload.get("skipped") or [])
        return ds

    # -- access -----------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[BrainRecording]:
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, index: int | slice) -> BrainRecording | list[BrainRecording]:
        if isinstance(index, slice):
            return [self._load(e) for e in self._entries[index]]
        entry = self._entries[index]
        return self._load(entry)

    @property
    def entries(self) -> list[DatasetEntry]:
        """Metadata-only view (no recording data loaded)."""
        return list(self._entries)

    @property
    def recordings(self) -> list[BrainRecording]:
        """Eagerly load every recording. Prefer iteration for large datasets."""
        return [self._load(e) for e in self._entries]

    @property
    def metadata(self) -> dict[str, Any]:
        modalities: dict[str, int] = {}
        subjects: set[str] = set()
        for e in self._entries:
            if e.modality:
                modalities[e.modality] = modalities.get(e.modality, 0) + 1
            if e.subject:
                subjects.add(e.subject)
        return {
            "source": self._source,
            "n_recordings": len(self._entries),
            "modalities": modalities,
            "subjects": sorted(subjects),
            "skipped": list(self._skipped),
        }

    # -- filtering ---------------------------------------------------------------

    def filter(
        self,
        *,
        modality: str | None = None,
        subject: str | None = None,
        session: str | None = None,
    ) -> BrainDataset:
        """Return a new dataset with matching entries (original untouched)."""
        entries = [
            e
            for e in self._entries
            if (modality is None or e.modality == modality)
            and (subject is None or e.subject == subject)
            and (session is None or e.session == session)
        ]
        return BrainDataset(entries, source=self._source)

    # -- validation ----------------------------------------------------------------

    def validate(self) -> dict[str, Any]:
        """Try loading every recording; returns a report, never raises."""
        ok: list[str] = []
        errors: list[dict[str, str]] = []
        for e in self._entries:
            try:
                self._load(e)
                ok.append(e.recording_id)
            except Exception as exc:  # report, don't raise
                errors.append(
                    {"id": e.recording_id, "error_type": type(exc).__name__, "message": str(exc)}
                )
        return {"total": len(self._entries), "ok": len(ok), "errors": errors}

    # -- internals -------------------------------------------------------------------

    # Compound neuroimaging extensions invisible to Path.suffix.
    _NEUROIMAGING_SUFFIXES = (".nii.gz", ".dtseries.nii")

    @staticmethod
    def _is_candidate(path: Path, pattern: str | None, root: Path | None = None) -> bool:
        if pattern is not None and not _matches(path, pattern, root):
            return False
        name = path.name.lower()
        if name.endswith(BrainDataset._NEUROIMAGING_SUFFIXES):
            return True
        return path.suffix.lower() in _SUPPORTED_SUFFIXES or path.suffix.lower() == ".nii"

    @classmethod
    def _entry_for(
        cls, path: Path, root: Path | None, recording_id: str | None = None
    ) -> DatasetEntry:
        sidecar = _read_sidecar(path)
        rid = recording_id or (path.relative_to(root).as_posix() if root is not None else path.name)
        return DatasetEntry(
            path=path,
            recording_id=rid,
            modality=sidecar.get("modality") or _probe_modality(path),
            subject=sidecar.get("subject"),
            session=sidecar.get("session"),
            labels=sidecar.get("labels") if isinstance(sidecar.get("labels"), dict) else {},
            metadata={
                k: v
                for k, v in sidecar.items()
                if k not in {"modality", "subject", "session", "labels"}
            },
        )

    @staticmethod
    def _load(entry: DatasetEntry) -> BrainRecording:
        from obrian.data.formats import load_recording

        rec = load_recording(entry.path)
        rec.metadata.setdefault("dataset", {})
        rec.metadata["dataset"].update(
            {
                "id": entry.recording_id,
                "subject": entry.subject,
                "session": entry.session,
                "labels": dict(entry.labels),
            }
        )
        return rec


def _read_sidecar(path: Path) -> dict[str, Any]:
    """Read ``<file>.json`` dataset sidecar; returns {} when absent/invalid."""
    sidecar = path.with_suffix(path.suffix + ".json")
    if not sidecar.is_file():
        return {}
    try:
        meta = json.loads(sidecar.read_text())
    except json.JSONDecodeError as e:
        raise RecordingFormatError(f"Invalid JSON in sidecar {sidecar.name}: {e}") from e
    if not isinstance(meta, dict):
        raise RecordingFormatError(f"Sidecar {sidecar.name} must contain a JSON object.")
    return meta


def _probe_modality(path: Path) -> str | None:
    """Best-effort modality without loading full data.

    NumPy files fall back to the loader's default ('eeg') when no sidecar
    declares a modality — matching ``load_recording`` behaviour. MNE formats
    are probed via header info only (``preload=False``).
    """
    suffix = path.suffix.lower()
    name = path.name.lower()
    if suffix == ".nii" or name.endswith((".nii.gz", ".dtseries.nii")):
        return "fmri"  # NIfTI/CIFTI ingestion is fmri-only
    if suffix in (".npy", ".npz"):
        return "eeg"  # loader default; override via sidecar "modality"
    if suffix in {".fif", ".edf", ".bdf", ".vhdr", ".snirf", ".nir", ".hdr"}:
        try:
            from obrian.data.formats import load_recording

            return load_recording(path).modality
        except Exception:
            return None
    return None
