"""Small helpers for .obrian result bundles."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any


def _peek_bundle(path: Path) -> dict[str, Any]:
    try:
        with zipfile.ZipFile(path) as zf:
            return json.loads(zf.read("result.json"))
    except Exception:
        return {}


def _short(obj: Any, limit: int = 400) -> str:
    try:
        s = json.dumps(obj, default=str)
    except Exception:
        s = str(obj)
    return s if len(s) <= limit else s[:limit] + "…"
