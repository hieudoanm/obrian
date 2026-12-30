"""User-data probe sweep: one labelled dataset, many models, one leaderboard.

Glues the user probe layer (``userprobe.run_probe``) onto the benchmark
``Leaderboard`` aggregate — the user's own CSV becomes a leaderboard task,
probed identically across every requested model. Failure honesty is the
point: a model that cannot load or encode on this data is a result row
with the reason, never a silent omission.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import obrian
from obrian.benchmark.leaderboard import Leaderboard, ModelTaskResult
from obrian.benchmark.userprobe import run_probe


def sweep_models(
    runtime: Any,
    rows: list[dict[str, Any]],
    models: list[str],
    *,
    task_id: str,
    modality: str | None = None,
    base_dir: Path | None = None,
    device: str = "auto",
    batch_size: int = 8,
    board: Leaderboard | None = None,
    on_progress: Any = None,
) -> Leaderboard:
    """Probe every model on the same rows; return the populated leaderboard.

    ``on_progress(model, index, total)`` fires before each model so callers
    can narrate a long sweep. Model failures are recorded on the board as
    errored task entries — the sweep never aborts early.
    """
    if board is None:
        board = Leaderboard(device=device, obrian_version=obrian.__version__)
    total = len(models)
    for i, model in enumerate(models):
        if on_progress:
            on_progress(model, i, total)
        result = ModelTaskResult(task_id=task_id, modality=modality or "eeg")
        try:
            handle = runtime.load(model, device=device)
            try:
                probe = run_probe(
                    handle, rows, modality=modality, base_dir=base_dir, batch_size=batch_size
                )
            finally:
                runtime.unload(model)
        except Exception as e:  # noqa: BLE001 — any failure is a leaderboard row
            result.error = f"{type(e).__name__}: {e}"
        else:
            result.splits = probe["splits"]
            result.n_samples = probe["n_samples"]
            result.embedding_dim = probe["embedding_dim"]
            if task_id not in board.tasks:
                board.add_task(
                    task_id,
                    modality=modality or "eeg",
                    n_samples=probe["n_samples"],
                    n_classes=probe["n_classes"],
                )
        board.add_model_result(model, task_id, result)
    return board


def render_markdown(board_dict: dict[str, Any], dataset_desc: str) -> str:
    """Markdown table from a leaderboard dict — paste-ready for docs/README.

    Rows follow the board's own overall ranking (average rank); errored
    models list below with their failure reason.
    """
    rankings = board_dict.get("rankings") or {}
    overall = rankings.get("overall") or []
    models = board_dict.get("models") or {}
    lines = [
        f"## Frozen-embedding probe leaderboard — {dataset_desc}",
        "",
        f"generated {board_dict.get('generated_at', '?')} · obrian "
        f"{board_dict.get('obrian_version', '?')} · device {board_dict.get('device', '?')}",
        "",
        "| rank | model | task score | split detail | emb dim |",
        "|---|---|---|---|---|",
    ]
    for i, entry in enumerate(overall, start=1):
        model = entry["model"]
        tasks = (models.get(model) or {}).get("tasks") or {}
        # single-task user sweeps: show the task score directly
        bits = []
        emb_dim = "—"
        for _tid, t in sorted(tasks.items()):
            if t.get("error"):
                continue
            splits = t.get("splits") or {}
            emb_dim = t.get("embedding_dim") or "—"
            for split_name, metrics in sorted(splits.items()):
                bits.append(f"{split_name} {metrics.get('balanced_accuracy', 0):.3f}")
        score = _best_score(tasks)
        lines.append(f"| {i} | {model} | {score} | {'; '.join(bits) or '—'} | {emb_dim} |")
    failed = [
        (mid, t.get("error"))
        for mid, m in models.items()
        for t in (m.get("tasks") or {}).values()
        if t.get("error")
    ]
    for mid, err in failed:
        lines.append(f"| — | {mid} | failed | {err} | — |")
    lines += [
        "",
        "Frozen embeddings, linear probe, identical splits per model. "
        "Cross-subject/within-subject splits are subject-honest; pooled-mixed "
        "leaks subjects across train/test and is reference-only.",
    ]
    return "\n".join(lines) + "\n"


def _best_score(tasks: dict[str, Any]) -> str:
    scores = []
    for t in tasks.values():
        splits = t.get("splits") or {}
        cs = splits.get("cross-subject") or splits.get("within-subject")
        if cs and cs.get("balanced_accuracy") is not None:
            scores.append(cs["balanced_accuracy"])
    if not scores:
        return "—"
    return f"{max(scores):.3f}"
