"""Projects workspace — item resolution, picker, add/remove/note, open."""

from __future__ import annotations

import time
from typing import Any

from PySide6.QtCore import Property, Signal, Slot

from obrian_desktop.core.state.ops_projects import ITEM_KINDS


class ItemsMixin:
    """Workspace state lives on the controller (see ``__init__.py``)."""

    workspaceChanged = Signal()

    # -- props -----------------------------------------------------------------

    @Property("QVariantList", notify=workspaceChanged)
    def workspace(self) -> list[dict[str, Any]]:
        return self._items

    @Property(str, notify=workspaceChanged)
    def pickerKind(self) -> str:
        return self._picker_kind

    @Property("QVariantList", notify=workspaceChanged)
    def pickerItems(self) -> list[dict[str, Any]]:
        """Library candidates for the current picker kind, flagged if added."""
        kind = self._picker_kind
        added = {it["ref_id"] for it in self._items if it["kind"] == kind}
        if kind == "recording":
            rows = [
                {
                    "id": r.id,
                    "name": r.name,
                    "detail": r.modality or r.format or "",
                    "exists": r.exists,
                }
                for r in self.ctx.state.recordings
            ]
        elif kind == "dataset":
            rows = [
                {"id": d.id, "name": d.name, "detail": d.root, "exists": True}
                for d in self.ctx.state.datasets
            ]
        elif kind == "pipeline":
            rows = [
                {"id": p["id"], "name": p["name"], "detail": f"{len(p['ops'])} ops", "exists": True}
                for p in self.ctx.state.pipelines()
            ]
        elif kind == "result":
            rows = self._result_candidates()
        else:
            rows = [
                {
                    "id": r["id"],
                    "name": r.get("label") or r.get("recording_name") or r["id"],
                    "detail": time.strftime("%Y-%m-%d", time.localtime(r["created_at"])),
                    "exists": True,
                }
                for r in self.ctx.state.benchmark_runs()
            ]
        return [
            {**row, "added": row["id"] in added} for row in sorted(rows, key=lambda r: r["name"])
        ]

    # -- slots -----------------------------------------------------------------

    @Slot(str)
    def setPickerKind(self, kind: str) -> None:
        if kind in ITEM_KINDS and kind != self._picker_kind:
            self._picker_kind = kind
            self.workspaceChanged.emit()

    @Slot(str, str)
    def addItem(self, kind: str, ref_id: str) -> None:
        if not self._selected or kind not in ITEM_KINDS:
            return
        if self.ctx.state.add_project_item(self._selected, kind, ref_id):
            self._reload_detail()

    @Slot(int)
    def removeItem(self, item_id: int) -> None:
        if self._selected and self.ctx.state.remove_project_item(item_id):
            self._reload_detail()

    @Slot(int, str)
    def setItemNote(self, item_id: int, note: str) -> None:
        self.ctx.state.update_project_item_note(item_id, note)

    @Slot(str, str)
    def openItem(self, kind: str, ref_id: str) -> None:
        """Jump to the owning page; selects the target where the page supports it."""
        page = {
            "recording": "recordings",
            "dataset": "datasets",
            "benchmark_run": "bench",
            "result": "experiments",
            "pipeline": "workbench",
        }.get(kind)
        if page is None:
            return
        if kind == "dataset":
            self.ctx.ctl_datasets.selectDataset(ref_id)
        elif kind == "benchmark_run":
            self.ctx.ctl_bench.viewRun(ref_id)
        self.ctx.navigate(page)

    @Slot(str)
    def handoff(self, target: str) -> None:
        """Send the project's recordings to Benchmark Lab or batch Experiments."""
        ids = [it["ref_id"] for it in self._items if it["kind"] == "recording" and it["exists"]]
        if not ids:
            self.errorOccurred.emit("Project has no available recordings to hand off")
            return
        if target == "bench":
            self.ctx.ctl_bench.setSelectedRecordings(ids)
            self.ctx.navigate("bench")
        elif target == "experiments":
            self.ctx.ctl_experiments.setBatchRecordings(ids)
            self.ctx.navigate("experiments")

    # -- internals ---------------------------------------------------------------

    def _result_candidates(self) -> list[dict[str, Any]]:
        """Saved ``.obrian`` bundles as picker candidates (ref = path)."""
        from pathlib import Path

        dirs = []
        try:
            dirs.append(self.ctx.sdk.runtime.config.results_dir)
        except Exception:
            pass
        rows = []
        for d in dirs:
            if not d or not Path(d).is_dir():
                continue
            for p in sorted(
                Path(d).glob("*.obrian"), key=lambda x: x.stat().st_mtime, reverse=True
            ):
                rows.append(
                    {
                        "id": str(p),
                        "name": p.stem,
                        "detail": "result bundle",
                        "exists": p.is_file(),
                    }
                )
        return rows

    def _resolve_items(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        recs = {r.id: r for r in self.ctx.state.recordings}
        dss = {d.id: d for d in self.ctx.state.datasets}
        runs = {r["id"]: r for r in self.ctx.state.benchmark_runs()}
        pipes = {p["id"]: p for p in self.ctx.state.pipelines()}
        out = []
        for row in rows:
            resolved = self._resolve_row(row, recs, dss, runs, pipes)
            out.append({**row, **resolved})
        return out

    @staticmethod
    def _resolve_row(
        row: dict[str, Any],
        recs: dict[str, Any],
        dss: dict[str, Any],
        runs: dict[str, Any],
        pipes: dict[str, Any],
    ) -> dict[str, Any]:
        from pathlib import Path

        kind, ref = row["kind"], row["ref_id"]
        if kind == "pipeline":
            pipe = pipes.get(ref)
            if pipe is None:
                return {"name": ref, "subtitle": "pipeline removed", "exists": False}
            return {
                "name": pipe["name"],
                "subtitle": f"pipeline · {len(pipe['ops'])} ops",
                "exists": True,
            }
        if kind == "result":
            p = Path(ref)
            if not p.is_file():
                return {
                    "name": p.name,
                    "subtitle": "result bundle missing",
                    "exists": False,
                    "path": ref,
                }
            return {"name": p.stem, "subtitle": "result bundle", "path": ref, "exists": True}
        if kind == "recording":
            r = recs.get(ref)
            if r is None:
                return {"name": ref, "subtitle": "recording removed", "exists": False}
            bits = [b for b in (r.modality, r.format) if b]
            if r.sfreq:
                bits.append(f"{r.sfreq:g} Hz")
            if r.duration_s:
                bits.append(f"{r.duration_s:.1f} s")
            return {
                "name": r.name,
                "subtitle": " · ".join(bits) or r.path,
                "path": r.path,
                "exists": r.exists,
            }
        if kind == "dataset":
            d = dss.get(ref)
            if d is None:
                return {"name": ref, "subtitle": "dataset removed", "exists": False}
            return {"name": d.name, "subtitle": d.root, "path": d.root, "exists": True}
        run = runs.get(ref)
        if run is None:
            return {"name": ref, "subtitle": "benchmark run removed", "exists": False}
        label = run.get("label") or run.get("recording_name") or ref
        stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(run["created_at"]))
        return {
            "name": label,
            "subtitle": f"benchmark run · {stamp} · {run.get('n_models', 0)} models",
            "exists": True,
        }
