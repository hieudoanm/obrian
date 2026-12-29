"""Result comparison — side-by-side summary of selected .obrian bundles."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, Signal, Slot

from obrian_desktop.controllers.experiments.helpers import (
    _peek_bundle,
    _preprocess_summary,
)

MAX_COMPARE = 4

_FIELDS = (
    ("Model", lambda m: m.get("model") or "—"),
    ("Version", lambda m: m.get("model_version") or "—"),
    ("Task", lambda m: m.get("task") or "—"),
    ("Duration (s)", lambda m: m.get("duration_seconds") or "—"),
    ("Output shape", lambda m: _shape(m)),
    ("Device", lambda m: _device(m)),
    ("Recording", lambda m: _recording(m)),
    ("Input preprocessing", lambda m: _preprocess_summary(_prov(m))),
)


def _shape(meta: dict[str, Any]) -> str:
    shape = meta.get("output_shape") or (meta.get("metadata") or {}).get("output_shape")
    return str(shape) if shape else "—"


def _prov(meta: dict[str, Any]) -> dict[str, Any]:
    p = meta.get("provenance")
    return p if isinstance(p, dict) else {}


def _device(meta: dict[str, Any]) -> str:
    p = _prov(meta)
    return str(p.get("device") or (p.get("runtime") or {}).get("device") or "—")


def _recording(meta: dict[str, Any]) -> str:
    p = _prov(meta)
    rec = p.get("recording") or p.get("input")
    if isinstance(rec, dict):
        rec = rec.get("name") or rec.get("path") or "—"
    return str(rec or "—")


class CompareMixin:
    """Compare state lives on the controller (see ``__init__.py``)."""

    compareChanged = Signal()

    @Property(int, notify=compareChanged)
    def compareCount(self) -> int:
        return len(self._compare_idx)

    @Property("QVariantList", notify=compareChanged)
    def compareColumns(self) -> list[dict[str, Any]]:
        return [
            {"index": i, "title": self._paths[i].name, "selected": True}
            for i in sorted(self._compare_idx)
            if i < len(self._paths)
        ]

    @Property("QVariantList", notify=compareChanged)
    def compareRows(self) -> list[dict[str, Any]]:
        cols = sorted(i for i in self._compare_idx if i < len(self._paths))
        if not cols:
            return []
        metas = [_peek_bundle(self._paths[i]) for i in cols]
        return [{"label": label, "cells": [fn(m) for m in metas]} for label, fn in _FIELDS]

    @Slot(int)
    def toggleCompareResult(self, index: int) -> None:
        if index < 0 or index >= len(self._paths):
            return
        if index in self._compare_idx:
            self._compare_idx.discard(index)
        elif len(self._compare_idx) < MAX_COMPARE:
            self._compare_idx.add(index)
        self.compareChanged.emit()

    @Slot()
    def clearCompareResults(self) -> None:
        if self._compare_idx:
            self._compare_idx.clear()
            self.compareChanged.emit()
