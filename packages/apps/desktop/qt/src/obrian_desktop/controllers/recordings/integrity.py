"""Library integrity controller — checksum verification + cleanup.

Runs the expensive hashing on a worker thread (with progress), then updates
the persisted checksums and refreshes the library. Missing files are
reported, never deleted silently — ``pruneMissing`` is a separate explicit
slot the UI gates behind a confirmation.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Qt, Signal, Slot

from obrian_desktop.controllers.recordings.session import RecordingSession
from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.integrity import sha256_file


class IntegrityController(QObject):
    verifyDone = Signal(int, int, int)  # checked, missing, changed

    def __init__(
        self,
        ctx: DesktopContext,
        session: RecordingSession,
        on_library_changed=None,
    ) -> None:
        super().__init__()
        self.ctx = ctx
        self.session = session
        self._on_library_changed = on_library_changed or (lambda: None)
        self._verify_task: int | None = None
        self._wired = False

    @Slot()
    def verifyFiles(self) -> None:
        if self._verify_task is not None:
            return
        entries = list(self.ctx.state.recordings)
        if not entries:
            self._set_status("Library is empty — nothing to verify")
            return
        self._set_status(f"Verifying {len(entries)} files…")
        self._verify_task = self.ctx.tasks.submit(
            lambda handle: self._verify_job(entries, handle),
            name="verify library",
        )
        self._wire()

    def _wire(self) -> None:
        if self._wired:
            return
        self._wired = True
        self.ctx.tasks.task_finished.connect(
            self._on_verify_done, Qt.ConnectionType.UniqueConnection
        )
        self.ctx.tasks.task_failed.connect(
            self._on_verify_failed, Qt.ConnectionType.UniqueConnection
        )

    def _verify_job(self, entries: list[Any], handle) -> dict[str, Any]:
        total = len(entries)
        done = [0]

        def hasher(path: str) -> str:
            digest = sha256_file(path)
            done[0] += 1
            handle.report(done[0] / total, f"{done[0]}/{total}")
            return digest

        return self.ctx.state.verify_library(hasher)

    def _on_verify_done(self, task_id: int, report: dict[str, Any]) -> None:
        if task_id != self._verify_task:
            return
        self._verify_task = None
        checked = report.get("checked", 0)
        missing = len(report.get("missing", []))
        changed = len(report.get("changed", []))
        self.verifyDone.emit(checked, missing, changed)
        self._on_library_changed()
        self.session.notify()
        msg = f"Verified {checked} files"
        if missing:
            msg += f" — {missing} missing"
        if changed:
            msg += f" — {changed} changed"
        if report.get("errors"):
            msg += f" — {len(report['errors'])} unreadable"
        self.ctx.state.log("library_verified", msg)
        self._set_status(msg)

    def _on_verify_failed(self, task_id: int, msg: str) -> None:
        if task_id != self._verify_task:
            return
        self._verify_task = None
        self.session.errorOccurred.emit(f"Verification failed: {msg}")

    @Slot()
    def pruneMissing(self) -> None:
        """Drop library entries whose files are gone (explicit cleanup)."""
        n = self.ctx.state.prune_missing()
        self._on_library_changed()
        self.session.notify()
        self.ctx.state.log("library_pruned", f"Removed {n} missing entries")
        self._set_status(f"Removed {n} missing entries" if n else "No missing files")

    @Slot(str, str, result=bool)
    def relinkRecording(self, entry_id: str, new_path: str) -> bool:
        """Repoint a library entry whose file was moved. Metadata is kept;
        the checksum is cleared so the next verify re-hashes the new file."""
        entry = self.ctx.state.relink_recording(entry_id, new_path)
        if entry is None:
            return False
        self._on_library_changed()
        self.session.notify()
        self.ctx.state.log("recording_relinked", f"Relinked {entry.name}")
        self._set_status(f"Relinked {entry.name}")
        return True

    @Slot(result="QVariantMap")
    def storageInfo(self) -> dict[str, Any]:
        return self.ctx.state.library_storage()

    def _set_status(self, text: str) -> None:
        fn = getattr(self.ctx, "set_status", None)
        if callable(fn):
            fn(text)
