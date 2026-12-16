"""Leaderboard aggregation: per-model task scores → ranked JSON.

Ranking follows the EEG-Arena convention: models are ranked per task by
cross-subject balanced accuracy, then aggregated by **average rank** and
**top-5 count** across tasks. JSON is versioned (``schema``) so the landing
page can evolve safely.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = "obrian-leaderboard/1"


@dataclass
class ModelTaskResult:
    task_id: str
    modality: str
    splits: dict[str, dict[str, Any]] = field(default_factory=dict)
    n_samples: int = 0
    embedding_dim: int | None = None
    error: str | None = None

    def primary_score(self) -> float | None:
        """Cross-subject balanced accuracy — the ranking metric."""
        cs = self.splits.get("cross-subject")
        if cs:
            return cs.get("balanced_accuracy")
        ws = self.splits.get("within-subject")
        return ws.get("balanced_accuracy") if ws else None


@dataclass
class Leaderboard:
    device: str
    obrian_version: str
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    task_errors: dict[str, str] = field(default_factory=dict)
    generated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def add_task(self, task_id: str, modality: str, n_samples: int, n_classes: int) -> None:
        self.tasks[task_id] = {
            "modality": modality,
            "n_samples": n_samples,
            "n_classes": n_classes,
        }

    def add_model_result(
        self,
        model_id: str,
        task_id: str,
        result: ModelTaskResult,
        *,
        params: int | None = None,
        checkpoint: str | None = None,
    ) -> None:
        entry = self.models.setdefault(
            model_id, {"params": params, "checkpoint": checkpoint, "tasks": {}}
        )
        if params is not None:
            entry["params"] = params
        entry["tasks"][task_id] = {
            "splits": result.splits,
            "n_samples": result.n_samples,
            "embedding_dim": result.embedding_dim,
            "error": result.error,
        }

    # -- ranking ---------------------------------------------------------

    def rankings(self) -> dict[str, Any]:
        """Per-task ranks + aggregate average rank / top-5 count."""
        per_task: dict[str, list[tuple[str, float]]] = {}
        for model_id, m in self.models.items():
            for task_id, t in m["tasks"].items():
                if t.get("error"):
                    continue
                score = _score_of(t)
                if score is not None:
                    per_task.setdefault(task_id, []).append((model_id, score))

        task_ranks: dict[str, dict[str, int]] = {}
        for task_id, scored in per_task.items():
            scored.sort(key=lambda kv: kv[1], reverse=True)
            task_ranks[task_id] = {mid: i + 1 for i, (mid, _) in enumerate(scored)}

        agg: dict[str, dict[str, Any]] = {}
        for model_id, m in self.models.items():
            ranks = [
                task_ranks[t][model_id]
                for t in m["tasks"]
                if t in task_ranks and model_id in task_ranks[t]
            ]
            if not ranks:
                continue
            agg[model_id] = {
                "avg_rank": sum(ranks) / len(ranks),
                "top5_count": sum(1 for r in ranks if r <= 5),
                "n_tasks_ranked": len(ranks),
            }

        overall = sorted(agg.items(), key=lambda kv: kv[1]["avg_rank"])
        return {
            "tasks": {tid: dict(r) for tid, r in task_ranks.items()},
            "overall": [{"model": mid, **stats} for mid, stats in overall],
        }

    # -- serialisation ---------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "generated_at": self.generated_at,
            "obrian_version": self.obrian_version,
            "device": self.device,
            "tasks": self.tasks,
            "task_errors": self.task_errors,
            "models": self.models,
            "rankings": self.rankings(),
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return path


def merge_boards(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge partial leaderboard dicts (e.g. per-modality CI legs) into one.

    Tasks and model entries are unioned; rankings are recomputed over the
    merged task set so ``avg_rank``/``top5_count`` reflect all tasks.
    """
    if not parts:
        raise ValueError("merge_boards requires at least one leaderboard dict")
    board = Leaderboard(
        device="mixed",
        obrian_version=str(parts[0].get("obrian_version") or "unknown"),
    )
    board.generated_at = max(str(p.get("generated_at") or "") for p in parts)
    for part in parts:
        board.tasks.update(part.get("tasks") or {})
        board.task_errors.update(part.get("task_errors") or {})
        for model_id, m in (part.get("models") or {}).items():
            entry = board.models.setdefault(
                model_id,
                {
                    "params": m.get("params"),
                    "checkpoint": m.get("checkpoint"),
                    "tasks": {},
                },
            )
            if m.get("params") is not None:
                entry["params"] = m["params"]
            entry["tasks"].update(m.get("tasks") or {})
    return board.to_dict()


def _score_of(task_entry: dict[str, Any]) -> float | None:
    splits = task_entry.get("splits") or {}
    cs = splits.get("cross-subject")
    if cs and cs.get("balanced_accuracy") is not None:
        return cs["balanced_accuracy"]
    ws = splits.get("within-subject")
    if ws and ws.get("balanced_accuracy") is not None:
        return ws["balanced_accuracy"]
    return None
