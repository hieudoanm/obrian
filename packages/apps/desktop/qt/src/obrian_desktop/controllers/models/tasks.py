"""Background-task plumbing for ModelsController (mixin)."""

from __future__ import annotations


class TaskOpsMixin:
    """_run + task_finished/failed dispatch — expects ctx/_task_callbacks."""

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
