"""End-to-end leaderboard run: tasks × models → ranked JSON.

Usage::

    from obrian.benchmark import LeaderboardRunner

    lb = LeaderboardRunner(runtime, tasks=["eeg-bnci2014-001-mi"], models="all")
    board = lb.run()
    board.save("leaderboard.json")
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from obrian.benchmark.leaderboard import Leaderboard, ModelTaskResult
from obrian.benchmark.probe import embed_samples, evaluate_embeddings
from obrian.benchmark.tasks import (
    BenchTask,
    TaskData,
    ensure_tasks,
    get_task,
    list_tasks,
)

if TYPE_CHECKING:
    from obrian.core.runtime import BrainRuntime


def _exc_text(exc: BaseException) -> str:
    """Format an exception including its __cause__/__context__ chain.

    Libraries like torchaudio wrap the real ``OSError`` from ``dlopen`` in a
    generic ``RuntimeError``; without the chain the underlying missing shared
    library is invisible in leaderboard JSON.
    """
    parts = [f"{type(exc).__name__}: {exc}"]
    seen: set[int] = set()
    cur = exc.__cause__ or exc.__context__
    while cur is not None and id(cur) not in seen and len(parts) < 6:
        seen.add(id(cur))
        parts.append(f"caused by {type(cur).__name__}: {cur}")
        cur = cur.__cause__ or cur.__context__
    return " | ".join(parts)


class LeaderboardRunner:
    """Runs frozen-embedding probes for models × tasks and aggregates ranks."""

    def __init__(
        self,
        runtime: BrainRuntime,
        *,
        tasks: list[str] | None = None,
        models: list[str] | str = "all",
        modalities: list[str] | None = None,
        device: str = "auto",
        batch_size: int = 8,
        continue_on_error: bool = True,
    ) -> None:
        ensure_tasks()
        self.runtime = runtime
        all_tasks = list_tasks()
        if modalities:
            wanted = set(modalities)
            all_tasks = [t for t in all_tasks if t.modality in wanted]
        if tasks:
            wanted_tasks = set(tasks)
            all_tasks = [t for t in all_tasks if t.id in wanted_tasks]
            missing = wanted_tasks - {t.id for t in all_tasks}
            if missing:
                raise KeyError(f"Unknown benchmark tasks: {', '.join(sorted(missing))}")
        self.task_ids = [t.id for t in all_tasks]
        self.models = self._resolve_models(models, all_tasks)
        self.device = device
        self.batch_size = batch_size
        self.continue_on_error = continue_on_error
        self._task_cache: dict[str, TaskData] = {}

    def _resolve_models(self, models: list[str] | str, tasks: list[BenchTask]) -> list[str]:
        if models != "all":
            return list(models)
        task_modalities = {t.modality for t in tasks}
        return [m.id for m in self.runtime.list_models() if task_modalities & set(m.modalities)]

    def _load_task(self, task_id: str) -> TaskData:
        if task_id not in self._task_cache:
            task: BenchTask = get_task(task_id)
            samples, class_names = task.loader()
            data = TaskData(task=task, samples=samples, class_names=class_names)
            data.task = task
            self._task_cache[task_id] = data
        return self._task_cache[task_id]

    def run(self) -> Leaderboard:
        import obrian

        board = Leaderboard(device=self.device, obrian_version=obrian.__version__)
        task_data: dict[str, TaskData] = {}
        task_errors: dict[str, str] = {}
        for tid in self.task_ids:
            try:
                task_data[tid] = self._load_task(tid)
            except Exception as e:
                task_errors[tid] = _exc_text(e)
                print(f"[bench] task '{tid}' failed to load: {task_errors[tid]}")
        board.task_errors = task_errors
        self.task_ids = list(task_data)
        for tid, td in task_data.items():
            board.add_task(tid, td.task.modality, len(td.samples), td.task.n_classes)
        if task_errors:
            print(f"[bench] skipped {len(task_errors)} task(s): {', '.join(task_errors)}")
        if not self.task_ids:
            return board

        manifests = {m.id: m for m in self.runtime.list_models()}
        for model_id in self.models:
            manifest = manifests.get(model_id)
            params = (manifest.architecture or {}).get("params") if manifest else None
            try:
                handle = self.runtime.load(model_id, device=self.device)
            except Exception as e:
                for tid in self.task_ids:
                    board.add_model_result(
                        model_id,
                        tid,
                        ModelTaskResult(
                            task_id=tid,
                            modality="",
                            error=f"load failed: {_exc_text(e)}",
                        ),
                        params=params,
                    )
                if not self.continue_on_error:
                    raise
                continue
            try:
                for tid in self.task_ids:
                    td = task_data[tid]
                    supported = manifest.modalities if manifest else [td.task.modality]
                    if td.task.modality not in supported:
                        board.add_model_result(
                            model_id,
                            tid,
                            ModelTaskResult(
                                task_id=tid,
                                modality=td.task.modality,
                                error=f"model does not support modality '{td.task.modality}'",
                            ),
                            params=params,
                        )
                        continue
                    try:
                        X = embed_samples(handle, td.samples, batch_size=self.batch_size)
                        splits = evaluate_embeddings(X, td.samples, td.task)
                        board.add_model_result(
                            model_id,
                            tid,
                            ModelTaskResult(
                                task_id=tid,
                                modality=td.task.modality,
                                splits=splits,
                                n_samples=len(td.samples),
                                embedding_dim=int(X.shape[1]) if X.ndim == 2 else None,
                            ),
                            params=params,
                        )
                    except Exception as e:
                        board.add_model_result(
                            model_id,
                            tid,
                            ModelTaskResult(
                                task_id=tid,
                                modality=td.task.modality,
                                error=_exc_text(e),
                                n_samples=len(td.samples),
                            ),
                            params=params,
                        )
                        if not self.continue_on_error:
                            raise
            finally:
                try:
                    handle.unload()
                except Exception:
                    pass
        return board
