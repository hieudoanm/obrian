"""Models page controller — catalogue grid, detail view, lifecycle, compat."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, QObject, Qt, Signal, Slot

from obrian_desktop.core.context import DesktopContext

_MODALITIES = ["eeg", "meg", "ieeg", "fnirs", "fmri"]

_BADGE = {
    "installed": ("Installed", "success"),
    "loading": ("Loading…", "accent"),
    "loaded": ("Loaded", "accent"),
    "available": ("Available", "neutral"),
}


def _params_of(m: Any) -> float:
    arch = getattr(m, "architecture", None) or {}
    best = -1.0
    for key, value in arch.items():
        if "param" not in str(key).lower():
            continue
        try:
            best = max(best, float(str(value).replace("_", "")))
        except (TypeError, ValueError):
            continue
    return best


def _fmt_params(n: float) -> str:
    if n < 0:
        return ""
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    if n >= 1e6:
        return f"{n / 1e6:.0f}M"
    if n >= 1e3:
        return f"{n / 1e3:.0f}K"
    return f"{n:.0f}"


def _verified_summary(m: Any) -> str:
    verification = getattr(m, "verification", None) or {}
    parts = []
    for modality, v in verification.items():
        if not getattr(v, "inference_verified", False):
            continue
        devices = ", ".join(getattr(v, "hardware_verified", []) or []) or "device unknown"
        parts.append(f"{modality} ({devices})")
    return "Inference-verified: " + (", ".join(parts) if parts else "none yet")


def _manifest_card(m: Any, state: str) -> dict[str, Any]:
    text, kind = _BADGE[state]
    sub = " · ".join(x for x in (m.provider, m.status or "experimental") if x)
    caps = ", ".join(m.capabilities or [])
    params = _fmt_params(_params_of(m))
    return {
        "id": m.id,
        "name": m.name or m.id,
        "sub": sub,
        "modalities": ", ".join(m.modalities).upper(),
        "verified": _verified_summary(m),
        "footer": " · ".join(b for b in (caps, f"{params} params" if params else "") if b),
        "badgeText": text,
        "badgeKind": kind,
    }


class ModelsController(QObject):
    modelsChanged = Signal()
    detailChanged = Signal()
    compatChanged = Signal()
    busyChanged = Signal()
    errorOccurred = Signal(str)
    removeRequested = Signal(str)  # model id — QML confirms, then calls confirmRemove()

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._manifests: list[Any] = []
        self._current: Any = None
        self._sort = "name"
        self._modality = ""
        self._status_filter = "all"
        self._query = ""
        self._pending_action: str | None = None
        self._busy_label = ""
        self._compat_pending: tuple[str, str] | None = None
        self._compat_task: int | None = None
        self._compat_report: list[dict[str, str]] = []
        self._catalog_error = ""

    # -- catalogue -------------------------------------------------------------

    @Property(list, notify=modelsChanged)
    def models(self) -> list[dict[str, Any]]:
        installed = self.ctx.sdk.installed_ids()
        loaded = set(self.ctx.sdk.loaded_ids())
        out = []
        for m in self._visible():
            state = (
                "loaded" if m.id in loaded else "installed" if m.id in installed else "available"
            )
            out.append(_manifest_card(m, state))
        return out

    @Property(str, notify=modelsChanged)
    def countText(self) -> str:
        return f"Found {len(self._visible())} / {len(self._manifests)} models"

    @Property(str, notify=modelsChanged)
    def emptyText(self) -> str:
        return "No models match your filters."

    @Property(str, notify=modelsChanged)
    def catalogError(self) -> str:
        return self._catalog_error

    @Property("QVariantList", notify=modelsChanged)
    def modalities(self) -> list[str]:
        return [""] + _MODALITIES

    @Property("QVariantList", notify=modelsChanged)
    def statusFilters(self) -> list[str]:
        return ["all", "installed", "not_installed"]

    def _visible(self) -> list[Any]:
        query = self._query.strip().lower()
        installed = self.ctx.sdk.installed_ids()
        out = []
        for m in self._manifests:
            if self._modality and self._modality not in (m.modalities or []):
                continue
            is_installed = m.id in installed
            if self._status_filter == "installed" and not is_installed:
                continue
            if self._status_filter == "not_installed" and is_installed:
                continue
            if query:
                hay = " ".join(
                    [m.id, m.name or "", m.provider or "", m.description or ""]
                    + list(m.modalities or [])
                    + list(m.capabilities or [])
                ).lower()
                if query not in hay:
                    continue
            out.append(m)
        if self._sort == "params":
            out.sort(key=_params_of, reverse=True)
        else:
            out.sort(key=lambda m: (m.name or m.id).lower())
        return out

    @Slot()
    def refresh(self) -> None:
        try:
            self._manifests = self.ctx.sdk.list_models(self._query.strip())
            self._catalog_error = ""
        except Exception as e:
            self._manifests = []
            self._catalog_error = str(e)
            self.errorOccurred.emit(f"Model catalogue unavailable: {e}")
        set_status = getattr(self.ctx, "set_status", None)
        if callable(set_status):
            set_status(f"{len(self._manifests)} models")
        self.modelsChanged.emit()
        if self._current is not None:
            self._emit_detail()

    @Slot(str)
    def setSearchText(self, text: str) -> None:
        self._query = text
        self.refresh()

    @Slot(str)
    def setSort(self, key: str) -> None:
        self._sort = key
        self.modelsChanged.emit()

    @Slot(str)
    def setModality(self, mod: str) -> None:
        self._modality = mod
        self.modelsChanged.emit()

    @Slot(str)
    def setStatusFilter(self, key: str) -> None:
        self._status_filter = key
        self.modelsChanged.emit()

    @Slot()
    def clearFilters(self) -> None:
        self._query = ""
        self._modality = ""
        self._status_filter = "all"
        self._sort = "name"
        self.refresh()

    # -- detail -----------------------------------------------------------------

    @Property(bool, notify=detailChanged)
    def detailVisible(self) -> bool:
        return self._current is not None

    @Property("QVariantMap", notify=detailChanged)
    def detail(self) -> dict[str, Any]:
        m = self._current
        if m is None:
            return {
                "id": "",
                "name": "",
                "description": "",
                "badgeText": "",
                "badgeKind": "neutral",
                "installed": False,
                "loaded": False,
                "capabilities": "",
                "modalities": "",
                "publishedModalities": "",
                "devices": "",
                "inputRows": [],
                "provider": "",
                "repository": "",
                "license": "",
                "statusLabel": "",
                "installEnabled": False,
                "loadEnabled": False,
                "loadText": "Load",
                "removeEnabled": False,
                "installText": "Install",
            }
        installed = self.ctx.sdk.is_installed(m.id)
        loaded = m.id in self.ctx.sdk.loaded_ids()
        state = "loaded" if loaded else "installed" if installed else "available"
        badge_text, badge_kind = _BADGE[state]

        inp_rows: list[str] = []
        inp = m.input
        if inp is not None:
            if inp.representation:
                inp_rows.append(f"Representation: {inp.representation}")
            if inp.sampling_rate_hz:
                inp_rows.append(f"Sampling rate: {inp.sampling_rate_hz} Hz")
            if inp.units:
                inp_rows.append(f"Units: {inp.units}")
            if inp.channels:
                inp_rows.append(
                    "Channels: " + ", ".join(f"{k}={v}" for k, v in inp.channels.items())
                )
            if inp.window:
                inp_rows.append("Window: " + ", ".join(f"{k}={v}" for k, v in inp.window.items()))

        src = m.source or {}
        repo = src.get("repository") or src.get("repo") or src.get("url")
        caps = m.capabilities or []
        return {
            "id": m.id,
            "name": m.name or m.id,
            "description": m.description or "",
            "badgeText": badge_text,
            "badgeKind": badge_kind,
            "installed": installed,
            "loaded": loaded,
            "capabilities": ", ".join(caps) if caps else "—",
            "modalities": ", ".join(m.modalities) or "—",
            "publishedModalities": (
                ", ".join(m.published_modalities)
                if m.published_modalities and set(m.published_modalities) != set(m.modalities)
                else ""
            ),
            "devices": ", ".join(m.supported_devices),
            "inputRows": inp_rows
            or (["Declared but empty"] if inp is not None else ["Not declared in manifest."]),
            "provider": m.provider or "—",
            "repository": repo or "—",
            "license": f"code: {m.license.code}, weights: {m.license.weights}",
            "statusLabel": self._busy_label,
            "installEnabled": not self._busy() and not installed,
            "loadEnabled": installed and not self._busy(),
            "loadText": "Unload" if loaded else "Load",
            "removeEnabled": installed and not self._busy(),
            "installText": "Installed" if installed else "Install",
        }

    @Property("QVariantList", notify=compatChanged)
    def recordings(self) -> list[dict[str, str]]:
        return [{"id": e.id, "name": e.name} for e in self.ctx.state.recordings]

    @Property("QVariantList", notify=compatChanged)
    def compatReport(self) -> list[dict[str, str]]:
        return self._compat_report

    @Slot(str)
    def openModel(self, model_id: str) -> None:
        manifest = next((m for m in self._manifests if m.id == model_id), None)
        if manifest is None:
            return
        self._current = manifest
        self._compat_report = []
        self._emit_detail()

    @Slot()
    def closeDetail(self) -> None:
        self._current = None
        self.detailChanged.emit()

    def _emit_detail(self) -> None:
        self.detailChanged.emit()
        self.compatChanged.emit()

    # -- lifecycle actions --------------------------------------------------------

    def _busy(self) -> bool:
        return self._pending_action is not None

    @Slot()
    def install(self) -> None:
        m = self._current
        if m is None:
            return
        self.ctx.state.log("model_install_started", f"Installing {m.id}")
        self._run(
            f"Installing {m.id}",
            lambda: self.ctx.sdk.pull(m.id),
            lambda _r: (
                self.ctx.state.log("model_installed", f"Installed {m.id}"),
                self._set_status(f"Installed {m.id}"),
            ),
        )

    @Slot()
    def loadToggle(self) -> None:
        m = self._current
        if m is None:
            return
        loaded = m.id in self.ctx.sdk.loaded_ids()
        device = self.ctx.state.settings.default_device or "auto"
        if loaded:
            self._run(
                f"Unloading {m.id}",
                lambda: self.ctx.sdk.unload(m.id),
                lambda _r: self._set_status(f"Unloaded {m.id}"),
            )
        else:
            self._run(
                f"Loading {m.id} on {device}",
                lambda: self.ctx.sdk.load(m.id, device=device),
                lambda _r: self._set_status(f"Loaded {m.id}"),
                on_fail=lambda msg: self.errorOccurred.emit(f"Load failed: {msg}"),
            )

    @Slot()
    def requestRemove(self) -> None:
        m = self._current
        if m is not None:
            self.removeRequested.emit(m.id)

    @Slot()
    def confirmRemove(self) -> None:
        m = self._current
        if m is None:
            return
        self._run(
            f"Removing {m.id}",
            lambda: self.ctx.sdk.remove(m.id),
            lambda _r: self._set_status(f"Removed {m.id}"),
        )

    # -- compatibility -------------------------------------------------------------

    @Slot(str)
    def checkCompat(self, recording_id: str) -> None:
        m = self._current
        if m is None or not recording_id:
            return
        entry = self.ctx.state.recording(recording_id)
        if entry is None:
            return
        self._compat_report = [{"text": "Inspecting…", "kind": "neutral"}]
        self.compatChanged.emit()
        self._compat_pending = (m.id, entry.id)
        self._compat_task = self.ctx.tasks.submit(
            lambda: (
                self.ctx.sdk.load_recording(entry.path, entry.modality),
                m,
            ),
            name="compatibility check",
        )
        self.ctx.tasks.task_finished.connect(
            self._on_compat_loaded, Qt.ConnectionType.UniqueConnection
        )
        self.ctx.tasks.task_failed.connect(
            self._on_compat_failed, Qt.ConnectionType.UniqueConnection
        )

    def _on_compat_loaded(self, task_id: int, result) -> None:
        if self._compat_pending is None or task_id != self._compat_task:
            return
        self._compat_pending = None
        self._compat_task = None
        recording, manifest = result
        try:
            report = self.ctx.sdk.inspect_compatibility(manifest, recording)
        except Exception as e:
            self._compat_report = [{"text": f"Check failed: {e}", "kind": "neutral"}]
            self.compatChanged.emit()
            return
        kind = {
            "compatible": "success",
            "requires_preprocessing": "warning",
            "incompatible": "error",
            "unknown": "neutral",
        }.get(report.status, "neutral")
        rows = [{"text": report.summary, "kind": kind}]
        for f in report.findings:
            lvl = getattr(f, "level", "info")
            k = {"error": "error", "warning": "warning"}.get(lvl, "neutral")
            msg = getattr(f, "message", str(f))
            field = getattr(f, "field", "")
            action = getattr(f, "action", "")
            text = f"[{field}] {msg}" + (f" — {action}" if action else "")
            rows.append({"text": text, "kind": k})
        self._compat_report = rows
        self.compatChanged.emit()

    def _on_compat_failed(self, task_id: int, msg: str) -> None:
        if task_id != self._compat_task:
            return
        self._compat_pending = None
        self._compat_task = None
        self._compat_report = [{"text": f"Compatibility check failed: {msg}", "kind": "neutral"}]
        self.compatChanged.emit()

    # -- task plumbing ----------------------------------------------------------------

    def _set_status(self, text: str) -> None:
        set_status = getattr(self.ctx, "set_status", None)
        if callable(set_status):
            set_status(text)

    def _run(self, name: str, fn, on_done, on_fail=None) -> None:
        if self._pending_action is not None:
            return
        self._pending_action = name
        self._busy_label = f"{name}…"
        self.busyChanged.emit()
        self._emit_detail()

        def wrapped():
            return fn()

        task_id = self.ctx.tasks.submit(wrapped, name=name)
        self._task_callbacks = getattr(self, "_task_callbacks", {})
        self._task_callbacks[task_id] = (on_done, on_fail)
        if not getattr(self, "_wired", False):
            self._wired = True
            self.ctx.tasks.task_finished.connect(self._on_task_finished)
            self.ctx.tasks.task_failed.connect(self._on_task_failed)

    def _on_task_finished(self, task_id: int, result) -> None:
        cb = getattr(self, "_task_callbacks", {}).pop(task_id, None)
        if cb is None:
            return
        on_done, _on_fail = cb
        self._pending_action = None
        self._busy_label = ""
        self.busyChanged.emit()
        self.refresh()
        if self._current is not None:
            self._emit_detail()
        on_done(result)

    def _on_task_failed(self, task_id: int, msg: str) -> None:
        cb = getattr(self, "_task_callbacks", {}).pop(task_id, None)
        if cb is None:
            return
        _on_done, on_fail = cb
        self._pending_action = None
        self._busy_label = ""
        self.busyChanged.emit()
        self._emit_detail()
        if on_fail:
            on_fail(msg)
        else:
            self.errorOccurred.emit(f"Operation failed: {msg}")
