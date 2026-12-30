"""Probe + leaderboard sweep mixin — user-labelled CSV probing.

One flow serves both features: probing one model IS a sweep of size one.
Results persist as versioned ``obrian-leaderboard/1`` JSON next to the
desktop state file, so the table survives restarts and boards merge with
the benchmark lab's CLI tooling.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, Signal, Slot


class ProbeMixin:
    """Probe state lives on the facade controller."""

    probeChanged = Signal()

    # -- properties --------------------------------------------------------

    @Property(str, notify=probeChanged)
    def probeCsv(self) -> str:
        return self._probe_csv

    @Property(int, notify=probeChanged)
    def probeRowCount(self) -> int:
        return len(self._probe_rows)

    @Property(bool, notify=probeChanged)
    def probeBusy(self) -> bool:
        return self._probe_busy

    @Property(str, notify=probeChanged)
    def probeError(self) -> str:
        return self._probe_error

    @Property("QVariantList", notify=probeChanged)
    def leaderboardRows(self) -> list[dict[str, Any]]:
        """Ranked table rows: scored models by avg-rank, then errored models."""
        return list(self._lb_rows)

    @Property("QVariantList", notify=probeChanged)
    def leaderboardHistory(self) -> list[dict[str, Any]]:
        return list(self._lb_history)

    @Property(str, notify=probeChanged)
    def leaderboardMeta(self) -> str:
        return self._lb_meta

    # -- slots ---------------------------------------------------------------

    @Slot(str)
    def pickProbeCsv(self, path: str) -> None:
        """QML FileDialog hands the chosen path here."""
        self._probe_error = ""
        try:
            rows = self.ctx.sdk.read_probe_csv(path)
        except Exception as e:
            self._probe_rows = []
            self._probe_csv = path
            self._probe_error = str(e)
            self.probeChanged.emit()
            return
        self._probe_csv = path
        self._probe_rows = rows
        self.probeChanged.emit()

    @Slot()
    def startProbeSweep(self) -> None:
        """Sweep the selected models on the picked CSV — one or many."""
        if self._probe_busy or not self._probe_rows or not self._selected_models:
            return
        models = sorted(self._selected_models)
        rows = self._probe_rows
        base_dir = str(Path(self._probe_csv).parent)
        csv_name = Path(self._probe_csv).stem
        task_id = f"probe-{csv_name}"

        def work(_handle):
            def progress(model, index, total):
                _handle.report(index / max(1, total), f"probing {model} ({index}/{total})")

            board = self.ctx.sdk.sweep_models(
                self.ctx.sdk.runtime,
                rows,
                models,
                task_id=task_id,
                base_dir=base_dir,
                on_progress=progress,
            )
            board_dict = board.to_dict()
            out = self._leaderboard_dir() / f"{csv_name}-{uuid.uuid4().hex[:8]}.json"
            self.ctx.sdk.leaderboard_save(board, out)
            return {"board": board_dict, "path": str(out), "csv": csv_name}

        task = self.ctx.tasks.submit(work, name=f"probe sweep — {csv_name}")
        self._probe_task = task
        self._probe_busy = True
        self._probe_error = ""
        self.probeChanged.emit()
        self._wire_probe_task(task)

    @Slot(str)
    def loadLeaderboard(self, path: str) -> None:
        """Render a persisted board from history."""
        try:
            data = json.loads(Path(path).read_text())
        except Exception as e:
            self._probe_error = str(e)
            self.probeChanged.emit()
            return
        self._render_board(data, Path(path).stem)

    @Slot()
    def refreshLeaderboardHistory(self) -> None:
        self._lb_history = self._scan_history()
        self.probeChanged.emit()

    # -- internals -----------------------------------------------------------

    def _wire_probe_task(self, task_id: int) -> None:
        def teardown():
            for sig, h in (
                (self.ctx.tasks.task_finished, on_done),
                (self.ctx.tasks.task_failed, on_fail),
            ):
                try:
                    sig.disconnect(h)
                except RuntimeError:
                    pass

        def on_done(tid: int, result: Any) -> None:
            if tid != task_id:
                return
            teardown()
            self._probe_busy = False
            self._render_board(result["board"], result["csv"])
            self._lb_history = self._scan_history()

        def on_fail(tid: int, message: str) -> None:
            if tid != task_id:
                return
            teardown()
            self._probe_busy = False
            self._probe_error = message
            self.probeChanged.emit()

        self.ctx.tasks.task_finished.connect(on_done)
        self.ctx.tasks.task_failed.connect(on_fail)

    def _render_board(self, board_dict: dict[str, Any], label: str) -> None:
        from obrian_desktop.controllers.bench.probe_store import board_rows

        rankings = self.ctx.sdk.leaderboard_rankings(board_dict)
        self._lb_rows = board_rows(board_dict, rankings)
        stamp = str(board_dict.get("generated_at") or "")[:10]
        self._lb_meta = f"{label} · {len(self._lb_rows)} models · {stamp}"
        self.probeChanged.emit()

    def _leaderboard_dir(self) -> Path:
        d = Path(self.ctx.state._path).parent / "leaderboards"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _scan_history(self) -> list[dict[str, Any]]:
        from obrian_desktop.controllers.bench.probe_store import scan_history

        return scan_history(self._leaderboard_dir())
