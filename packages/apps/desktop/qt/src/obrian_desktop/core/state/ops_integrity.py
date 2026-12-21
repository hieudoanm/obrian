"""Recording integrity + storage operations (DesktopState mixin)."""

from __future__ import annotations

from typing import Any

from obrian_desktop.core.state.models import RecordingEntry


class IntegrityOps:
    """Checksums, missing-file cleanup, storage report.

    Expects ``self._conn`` plus the RecordingOps API (``recordings``,
    ``update_recording``, ``remove_recording``, ``log``).
    """

    # -- integrity / storage -------------------------------------------------

    def set_checksum(self, entry_id: str, checksum: str) -> RecordingEntry | None:
        return self.update_recording(entry_id, checksum=checksum)

    def library_storage(self) -> dict[str, Any]:
        """Storage footprint of the library — live file checks, no hashing."""
        entries = self.recordings
        present = [e for e in entries if e.exists]
        return {
            "entries": len(entries),
            "present": len(present),
            "missing": len(entries) - len(present),
            "total_bytes": sum(e.file_size or 0 for e in present),
            "checksummed": sum(1 for e in entries if e.checksum),
        }

    def prune_missing(self) -> int:
        """Remove library entries whose files no longer exist. Returns count."""
        gone = [e.id for e in self.recordings if not e.exists]
        for entry_id in gone:
            self.remove_recording(entry_id)
        return len(gone)

    def verify_library(self, hasher: Any) -> dict[str, Any]:
        """Run ``hasher(path) -> sha256`` over every present file.

        Updates stored checksums and reports missing/changed files. The
        hasher is injected so callers can stream progress / run off-thread.
        """
        report: dict[str, Any] = {"checked": 0, "missing": [], "changed": [], "errors": []}
        for e in self.recordings:
            if not e.exists:
                report["missing"].append(e.name)
                continue
            try:
                digest = hasher(e.path)
            except OSError as exc:
                report["errors"].append(f"{e.name}: {exc}")
                continue
            report["checked"] += 1
            stored = e.checksum or ""
            if stored and stored != digest:
                report["changed"].append(e.name)
            if stored != digest:
                self.set_checksum(e.id, digest)
        return report
