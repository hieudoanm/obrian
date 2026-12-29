"""Run-experiment wizard state (ExperimentsController mixin)."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Slot


class WizardMixin:
    """Wizard props/slots — expects ctx/_wiz_*/_recording_obj/_manifest."""

    def _rec_options(self) -> list[dict[str, str]]:
        return [{"id": e.id, "name": e.name} for e in self.ctx.state.recordings]

    def _model_options(self) -> list[dict[str, str]]:
        try:
            installed = self.ctx.sdk.installed_ids()
            out = []
            for m in self.ctx.sdk.list_models():
                if m.id in installed:
                    out.append({"id": m.id, "name": m.name or m.id})
            return out
        except Exception:
            return []

    @Slot()
    def openWizard(self) -> None:
        self._wiz_open = True
        self._wiz_rec_id = ""
        self._wiz_model_id = ""
        self._wiz_input = {}
        self._wiz_device = self.ctx.state.settings.default_device or "auto"
        try:
            self._wiz_output = str(self.ctx.sdk.runtime.config.results_dir)
        except Exception:
            self._wiz_output = ""
        self._wiz_compat = ""
        self._wiz_input = {}
        self._wiz_progress = ""
        self._recording_obj = None
        self._manifest = None
        self.wizardChanged.emit()

    @Slot()
    def closeWizard(self) -> None:
        self._wiz_open = False
        self.wizardChanged.emit()

    @Slot(str)
    def setWizardRec(self, entry_id: str) -> None:
        self._wiz_rec_id = entry_id
        self._recording_obj = None
        self._manifest = self.ctx.sdk.get_model(self._wiz_model_id) if self._wiz_model_id else None
        self._wiz_compat = ""
        self._wiz_progress = "Reading recording…"
        self._refresh_compat()
        entry = self.ctx.state.recording(entry_id)
        if entry is None:
            return
        self._pending_rec_task = self.ctx.tasks.submit(
            lambda: self.ctx.reader.load(entry.path, entry.modality),
            name="load recording",
        )
        self._pending_rec = entry_id
        self._ensure_wired()

    @Slot(str)
    def setWizardModel(self, model_id: str) -> None:
        self._wiz_model_id = model_id
        self._manifest = self.ctx.sdk.get_model(model_id) if model_id else None
        self._refresh_compat()

    @Slot(str)
    def setWizardDevice(self, device: str) -> None:
        self._wiz_device = device
        if self._wiz_input:
            self._wiz_input["device"] = device or "unknown"
            self.wizardChanged.emit()

    @Slot(str)
    def setWizardOutput(self, path: str) -> None:
        self._wiz_output = path

    def _refresh_compat(self) -> None:
        if self._recording_obj is None or self._manifest is None:
            return
        try:
            report = self.ctx.sdk.inspect_compatibility(self._manifest, self._recording_obj)
        except Exception as e:
            self._wiz_compat = f"Compatibility check failed: {e}"
            self.wizardChanged.emit()
            return
        kind = {
            "compatible": "Compatible",
            "requires_preprocessing": "Compatible after preprocessing",
            "incompatible": "Incompatible",
            "unknown": "Unknown",
        }.get(report.status, report.status)
        details = "; ".join(f.message for f in report.findings[:3])
        self._wiz_compat = f"{kind}. {details}" if details else kind
        self._wiz_input = self._build_input_info(report)
        self.wizardChanged.emit()

    def _build_input_info(self, report: Any) -> dict[str, Any]:
        """Structured model-input inspection for the wizard (A4)."""
        from obrian_desktop.core.model_input import inspect_model_input

        try:
            return inspect_model_input(
                self._recording_obj,
                self._manifest,
                device=self._wiz_device or "auto",
                compatibility=report,
            )
        except Exception as exc:
            return {"schema": "obrian.model-input/1", "error": str(exc)}

    def _wiz_defaults(self) -> None:
        self._wiz_output = ""
        try:
            self._wiz_output = str(self.ctx.sdk.runtime.config.results_dir)
        except Exception:
            pass
        self._wiz_device = self.ctx.state.settings.default_device or "auto"
