"""Leaderboard persistence — scan/render helpers, no Qt."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def scan_history(directory: Path) -> list[dict[str, Any]]:
    """Newest-first metadata rows for every readable board in ``directory``."""
    out = []
    for p in sorted(directory.glob("*.json"), reverse=True):
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue  # corrupt file — skip, never crash the list
        out.append(
            {
                "path": str(p),
                "name": p.stem,
                "models": len(data.get("models") or {}),
                "date": str(data.get("generated_at") or "")[:10],
            }
        )
    return out


def board_rows(board_dict: dict[str, Any], rankings: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten rankings + errors into table rows — errored models included."""
    rows = []
    for entry in rankings.get("overall", []):
        model_id = entry["model"]
        mdl = board_dict.get("models", {}).get(model_id, {})
        task_entry = next(iter((mdl.get("tasks") or {}).values()), {})
        splits = task_entry.get("splits") or {}
        primary = splits.get("cross-subject") or splits.get("within-subject") or {}
        rows.append(
            {
                "model": model_id,
                "avg_rank": round(entry["avg_rank"], 2),
                "accuracy": primary.get("balanced_accuracy"),
                "n_tasks": entry["n_tasks_ranked"],
                "error": "",
            }
        )
    # errored models are leaderboard rows too — silence is never honest
    for model_id, m in (board_dict.get("models") or {}).items():
        for t in (m.get("tasks") or {}).values():
            if t.get("error"):
                rows.append(
                    {
                        "model": model_id,
                        "avg_rank": None,
                        "accuracy": None,
                        "n_tasks": 0,
                        "error": t["error"],
                    }
                )
                break
    return rows
