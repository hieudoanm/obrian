"""obrian — OBrian CLI."""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from obrian import __version__
from obrian.core.config import Config
from obrian.core.exceptions import OpenBrainError
from obrian.core.inspection import inspect_model, runtime_diagnostics
from obrian.core.model_manager import ModelManager
from obrian.core.registry import Registry
from obrian.core.release import install_hint
from obrian.core.runtime import BrainRuntime
from obrian.data.formats import load_recording

app = typer.Typer(
    name="obrian",
    help="Run brain foundation models locally.",
    no_args_is_help=True,
    invoke_without_command=True,
)
console = Console()
err_console = Console(stderr=True)


def _manager() -> ModelManager:
    return ModelManager(Config())


def _runtime() -> BrainRuntime:
    return BrainRuntime(Config())


def _fail(e: OpenBrainError) -> None:
    err_console.print(f"[red]error:[/red] {e}")
    raise typer.Exit(code=1)


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", "-V", help="Show version and exit.", is_eager=True
    ),
) -> None:
    """OBrian — the omni runtime for open brain foundation models."""
    if version:
        console.print(f"obrian {__version__}")
        raise typer.Exit()


@app.command()
def version() -> None:
    """Show runtime version."""
    console.print(f"obrian {__version__}")


@app.command()
def search(
    query: str | None = typer.Argument(None, help="Filter by name, id or modality"),
    json_out: bool = typer.Option(False, "--json", help="Machine-readable output"),
) -> None:
    """Search available models in the registry."""
    results = Registry().search(query)
    if json_out:
        console.print_json(json.dumps([m.model_dump(mode="json") for m in results]))
        return
    table = Table(
        "NAME", "VERSION", "MODALITIES", "CAPABILITIES", "STATUS", "INFERENCE-VERIFIED", "LICENSE"
    )
    for m in results:
        verified = ", ".join(
            f"{mod}@{','.join(v.hardware_verified) or 'device-unknown'}"
            for mod, v in m.verification.items()
            if v.inference_verified
        )
        table.add_row(
            m.id,
            m.version,
            ",".join(m.modalities),
            ",".join(m.capabilities),
            m.status,
            verified or "none",
            m.license.weights,
        )
    console.print(table)


@app.command()
def pull(
    model: str = typer.Argument(..., help="Model id, e.g. universal-brain-base"),
) -> None:
    """Download a model checkpoint."""
    mgr = _manager()
    try:
        installed = mgr.pull(model)
    except OpenBrainError as e:
        _fail(e)
    size_mb = installed.size_bytes / 1e6
    console.print(f"[green]pulled[/green] {model} ({size_mb:.1f} MB) -> {installed.path}")


@app.command(name="list")
def list_models(
    json_out: bool = typer.Option(False, "--json", help="Machine-readable output"),
) -> None:
    """List installed models."""
    installed = _manager().list_installed()
    if json_out:
        console.print_json(
            json.dumps(
                [
                    {
                        "id": m.manifest.id,
                        "version": m.manifest.version,
                        "size_bytes": m.size_bytes,
                    }
                    for m in installed
                ]
            )
        )
        return
    table = Table("NAME", "VERSION", "SIZE", "STATUS")
    for m in installed:
        table.add_row(m.manifest.id, m.manifest.version, _human_size(m.size_bytes), "installed")
    console.print(table if installed else "[dim]no models installed[/dim]")


@app.command()
def show(
    model: str = typer.Argument(..., help="Model id"),
    json_out: bool = typer.Option(False, "--json", help="Machine-readable output"),
) -> None:
    """Show model manifest metadata."""
    manifest = _manager().get_manifest(model)
    if json_out:
        console.print_json(json.dumps(manifest.model_dump(mode="json")))
        return
    console.print(f"[bold]{manifest.name}[/bold] ({manifest.id})")
    console.print(f"  version:      {manifest.version}")
    console.print(f"  provider:     {manifest.provider}")
    console.print(f"  modalities:   {', '.join(manifest.modalities)} (implemented)")
    if manifest.published_modalities:
        console.print(f"  published:    {', '.join(manifest.published_modalities)}")
    console.print(f"  capabilities: {', '.join(manifest.capabilities)}")
    console.print(f"  status:       {manifest.status}")
    console.print(
        f"  license:      code={manifest.license.code} weights={manifest.license.weights}"
    )
    console.print(f"  devices:      {', '.join(manifest.supported_devices)}")
    if manifest.hardware is not None:
        hw = manifest.hardware
        verified = [d for d, s in hw.model_dump().items() if s == "verified"]
        console.print(f"  hw verified:  {', '.join(verified) if verified else 'none yet'}")
    inference = [
        f"{mod}@{','.join(v.hardware_verified) or 'device-unknown'}"
        for mod, v in manifest.verification.items()
        if v.inference_verified
    ]
    console.print(f"  inference:    {', '.join(inference) if inference else 'none yet'}")
    installed = _manager().is_installed(model)
    console.print(f"  installed:    {'yes' if installed else 'no'}")
    if manifest.description:
        console.print(f"  description:  {manifest.description}")


@app.command()
def inspect(
    model: str = typer.Argument(..., help="Model id"),
    json_out: bool = typer.Option(False, "--json", help="Machine-readable output"),
    runtime: bool = typer.Option(
        False, "--runtime", help="Load weights and report live diagnostics"
    ),
    device: str = typer.Option("auto", "--device", help="Device for --runtime"),
) -> None:
    """Inspect a model. Default is metadata-only: no download, no weights."""
    if runtime:
        diag = runtime_diagnostics(_runtime(), model, device=device)
        if json_out:
            console.print_json(json.dumps(diag))
            if diag.get("error"):
                raise typer.Exit(code=1)
            return
        if not diag.get("loaded"):
            error = diag["error"]
            console.print(
                f"[red]runtime diagnostics failed:[/red] "
                f"{error['category']} ({error['type']}): {error['message']}"
            )
            raise typer.Exit(code=1)
        console.print(f"[bold]{model}[/bold] — runtime diagnostics")
        dev = diag["device"]
        console.print(f"  device:   {dev['resolved']} (requested {dev['requested']})")
        info = diag["adapter_info"]
        if info is not None:
            console.print_json(json.dumps(info, indent=2, default=str))
        deps = {k: v for k, v in diag["dependencies"].items() if v}
        console.print(f"  deps:     {', '.join(f'{k}=={v}' for k, v in deps.items()) or 'none'}")
        console.print(f"  unloaded: {'yes' if diag.get('unloaded') else 'no'}")
        if diag.get("error"):
            error = diag["error"]
            console.print(
                f"  [yellow]adapter diagnostics unavailable[/yellow] "
                f"({error['category']}, {error['type']}): {error['message']}"
            )
            raise typer.Exit(code=1)
        for warning in diag.get("warnings", []):
            console.print(
                f"  [yellow]warning:[/yellow] {warning['stage']} failed "
                f"({warning['type']}): {warning['message']}"
            )
        return

    try:
        data = inspect_model(_manager(), model)
    except OpenBrainError as e:
        _fail(e)
    if json_out:
        console.print_json(json.dumps(data))
        return

    console.print(f"[bold]{data['name']}[/bold] ({data['id']})")
    console.print(f"  provider:     {data.get('provider') or 'unknown'}")
    console.print(f"  version:      {data['version']}")
    console.print(f"  installed:    {'yes' if data['installed'] else 'no'}")
    ver = data.get("verification") or {}
    mods = ", ".join(
        f"{m}{'*' if (v or {}).get('inference_verified') else ''}" for m, v in ver.items()
    ) or ", ".join(data["modalities"])
    console.print(f"  modalities:   {mods}   (* = inference-verified)")
    console.print(f"  capabilities: {', '.join(data['capabilities'])}")
    hw = data.get("hardware") or {}
    verified_hw = [d for d, st in hw.items() if st == "verified"]
    console.print(f"  hw verified:  {', '.join(verified_hw) or 'none yet'}")
    lic = data["license"]
    console.print(f"  license:      code={lic['code']} weights={lic['weights']}")
    arts = ", ".join(f"{a['name']}@{(a.get('revision') or '?')[:12]}" for a in data["artifacts"])
    if arts:
        console.print(f"  checkpoints:  {arts}")
    inp = data.get("input") or {}
    if inp.get("sampling_rate_hz"):
        console.print(f"  sampling:     {inp['sampling_rate_hz']} Hz")
    ch = inp.get("channels") or {}
    if ch.get("count"):
        console.print(f"  channels:     {ch['count']} ({ch.get('montage', 'montage n/a')})")
    win = inp.get("window") or {}
    if win:
        console.print(f"  window:       {win}")
    pp = data.get("preprocessing") or {}
    if pp:
        console.print(f"  preprocessing:{json.dumps(pp)}")
    deps = ", ".join(data["requirements"]["dependencies"]) or "none"
    console.print(f"  deps:         {deps}")
    adapter = data["adapter"]
    if adapter["error"]:
        error = adapter["error"]
        console.print(
            f"  [yellow]adapter info unavailable[/yellow] "
            f"({error['category']}, {error['type']}): {error['message']}"
        )
    elif data.get("description"):
        console.print(f"  description:  {data['description']}")


@app.command()
def ps(
    json_out: bool = typer.Option(False, "--json", help="Machine-readable output"),
) -> None:
    """List currently loaded models (entries from dead processes are hidden)."""
    loaded = _manager().alive_loaded_models()
    if json_out:
        console.print_json(json.dumps(loaded))
        return
    table = Table("NAME", "DEVICE", "PID")
    for m in loaded:
        table.add_row(m.get("model", "?"), m.get("device", "?"), str(m.get("pid", "?")))
    console.print(table if loaded else "[dim]no models loaded[/dim]")


@app.command()
def stream(
    model: str = typer.Argument(..., help="Model id"),
    name: str | None = typer.Option(None, "--name", "-n", help="LSL stream name"),
    type_: str | None = typer.Option(None, "--type", help="LSL stream type (e.g. EEG)"),
    window_s: float = typer.Option(4.0, "--window-s", help="Window length in seconds"),
    step_s: float = typer.Option(2.0, "--step-s", help="Window stride in seconds"),
    max_windows: int | None = typer.Option(
        None, "--max-windows", help="Stop after N windows (default: run until interrupted)"
    ),
    modality: str | None = typer.Option(None, "--modality", "-m", help="Override modality"),
    device: str = typer.Option("auto", "--device", "-d", help="cpu | mps | cuda[:N] | auto"),
    channels: str | None = typer.Option(
        None, "--channels", "-c", help="Comma-separated channel names to select"
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Save all window embeddings + timestamps to .npz at exit"
    ),
    outlet: bool = typer.Option(
        False,
        "--outlet",
        help="Publish embeddings back onto the LSL network (irregular-rate stream, "
        "timestamped with each source window's end time)",
    ),
    outlet_name: str | None = typer.Option(
        None, "--outlet-name", help="LSL stream name for the embedding outlet"
    ),
    resolve_timeout: float = typer.Option(10.0, "--resolve-timeout", help="LSL resolve seconds"),
) -> None:
    """Stream live LSL input through a model, window by window.

    Runs until Ctrl-C unless --max-windows is given. Each window is encoded
    independently; per-window shapes print as they complete. Windows never
    drop samples silently — backlog is counted and reported. With --outlet,
    embeddings are published back onto the LSL network timestamped with each
    window's end time, so downstream consumers can align them with the raw
    stream. Encode latency is measured per window and reported honestly —
    falling behind real time is visible, never hidden.
    """
    from obrian.data.stream import open_lsl_reader

    try:
        reader = open_lsl_reader(
            name=name,
            type_=type_,
            window_s=window_s,
            step_s=step_s,
            modality=modality,
            resolve_timeout=resolve_timeout,
        )
    except OpenBrainError as e:
        _fail(e)
    console.print(
        f"[green]streaming[/green] {reader.inlet.info().name()} "
        f"({reader.channel_count} ch @ {reader.sampling_rate:g} Hz) — "
        f"window {window_s:g}s step {step_s:g}s"
    )
    runtime = _runtime()
    embeddings: list = []
    spans: list = []
    latencies: list[float] = []
    n_done = 0
    lsl_outlet = None
    outlet_features: int | None = None
    try:
        handle = runtime.load(model, device=device)
        kwargs = {}
        if channels:
            kwargs["channels"] = [c.strip() for c in channels.split(",") if c.strip()]
        try:
            while max_windows is None or n_done < max_windows:
                rec = reader.next_window(timeout_s=max(30.0, window_s * 4))
                t_start = time.monotonic()
                result = handle.encode(rec, modality=modality, **kwargs)
                latencies.append(time.monotonic() - t_start)
                arr = _output_array(result["output"])
                embeddings.append(arr)
                spans.append([rec.metadata["lsl_t0"], rec.metadata["lsl_t1"]])
                n_done += 1
                if outlet:
                    from obrian.data.stream import flatten_embedding, open_embedding_outlet

                    flat = flatten_embedding(arr)
                    if lsl_outlet is None:
                        outlet_features = int(flat.size)
                        lsl_outlet, oname = open_embedding_outlet(
                            model=model,
                            source_stream=reader.inlet.info().name(),
                            n_features=outlet_features,
                            outlet_name=outlet_name,
                        )
                        console.print(
                            f"[green]outlet[/green] publishing '{oname}' ({outlet_features} ch)"
                        )
                    elif flat.size != outlet_features:
                        _fail(
                            OpenBrainError(
                                f"embedding size changed mid-stream "
                                f"({outlet_features} → {flat.size}) — the outlet cannot "
                                "publish inconsistent shapes. Check channel selection."
                            )
                        )
                    lsl_outlet.push_sample(flat, timestamp=rec.metadata["lsl_t1"])
                out = result["output"]
                shape = out.get("shape") if isinstance(out, dict) else None
                dropped = rec.metadata.get("samples_dropped_this_window", 0)
                warn = (
                    f" [yellow]({dropped} samples dropped — behind real time)[/yellow]"
                    if dropped
                    else ""
                )
                console.print(
                    f"  window {n_done}: shape {shape} ({latencies[-1]:.2f}s encode){warn}"
                )
        finally:
            runtime.unload(model)
    except KeyboardInterrupt:
        console.print(f"[dim]interrupted after {n_done} windows[/dim]")
    except OpenBrainError as e:
        _fail(e)
    if output is not None and embeddings:
        import numpy as np

        np.savez(
            output,
            embeddings=np.asarray(embeddings, dtype=np.float32),
            window_spans=np.asarray(spans, dtype=np.float64),
            window_s=window_s,
            step_s=step_s,
        )
        console.print(f"[green]saved[/green] {output} ({n_done} windows)")
    elif output is not None:
        console.print("[yellow]no windows encoded — nothing saved[/yellow]")
    if latencies:
        mean_lat = sum(latencies) / len(latencies)
        max_lat = max(latencies)
        ratio = mean_lat / step_s if step_s else 0.0
        verdict = "keeping up" if ratio < 1.0 else "BEHIND real time"
        console.print(
            f"[dim]encode latency: mean {mean_lat:.2f}s, max {max_lat:.2f}s "
            f"vs step {step_s:g}s — {verdict}[/dim]"
        )


def _output_array(output):
    import numpy as np

    if isinstance(output, dict):
        for key in ("embeddings", "features", "output", "embedding"):
            if key in output:
                output = output[key]
                break
    return np.asarray(output, dtype=np.float32)


@app.command()
def rm(
    model: str = typer.Argument(..., help="Model id to remove"),
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
) -> None:
    """Delete an installed model."""
    mgr = _manager()
    if not mgr.is_installed(model):
        _fail(OpenBrainError(f"Model '{model}' is not installed."))
    if not confirm and not typer.confirm(f"Delete '{model}' and its checkpoints?"):
        raise typer.Exit(code=0)
    try:
        mgr.remove(model)
    except OpenBrainError as e:
        _fail(e)
    console.print(f"[green]removed[/green] {model}")


@app.command()
def run(
    model: str = typer.Argument(..., help="Model id"),
    input_path: Path = typer.Option(..., "--input", "-i", help="Recording file (.fif, .edf, .npy)"),
    modality: str | None = typer.Option(None, "--modality", "-m", help="Override modality"),
    task: str = typer.Option("encode", "--task", "-t", help="Task (only 'encode' in v0.1)"),
    device: str = typer.Option("auto", "--device", "-d", help="cpu | mps | cuda[:N] | auto"),
    channels: str | None = typer.Option(
        None, "--channels", "-c", help="Comma-separated channel names to select"
    ),
    parcellate: str | None = typer.Option(
        None,
        "--parcellate",
        "-p",
        help="Parcellate a voxel NIfTI volume to an atlas ROI series first "
        "(e.g. schaefer400; requires the 'parcellate' extra)",
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Save embeddings + metadata to .npz"
    ),
    metadata_out: Path | None = typer.Option(
        None, "--metadata", help="Write provenance JSON to this path"
    ),
    json_out: bool = typer.Option(False, "--json", help="Machine-readable output"),
) -> None:
    """Run inference on a recording file."""
    if task != "encode":
        _fail(OpenBrainError(f"Unsupported task '{task}'. Only 'encode' is available in v0.1."))
    runtime = _runtime()
    try:
        recording = load_recording(input_path, modality=modality)
        if parcellate:
            from obrian.data.parcellate import parcellate_recording

            recording = parcellate_recording(recording, parcellate)
        handle = runtime.load(model, device=device)
        kwargs = {}
        if channels:
            kwargs["channels"] = [c.strip() for c in channels.split(",") if c.strip()]
        try:
            result = handle.encode(recording, modality=modality, **kwargs)
        finally:
            runtime.unload(model)
    except OpenBrainError as e:
        _fail(e)
    if output is not None:
        from obrian.core.provenance import write_run_output

        write_run_output(result, output, metadata_out)
        console.print(f"[green]saved[/green] {output}")
    elif metadata_out is not None:
        from obrian.core.provenance import write_provenance

        write_provenance(result["provenance"], metadata_out)
        console.print(f"[green]saved[/green] {metadata_out}")
    output = result["output"]
    shape = output.get("shape") if isinstance(output, dict) else None
    if json_out:
        meta = dict(result["metadata"])
        meta["shape"] = shape
        meta["dtype"] = output.get("dtype") if isinstance(output, dict) else None
        console.print_json(
            json.dumps({"model": result["model"], "task": result["task"], "metadata": meta})
        )
        return
    console.print(f"[green]encoded[/green] {result['model']} with {recording.modality}")
    console.print(f"  device: {result['metadata']['device']}")
    console.print(f"  shape:  {shape}")
    console.print(f"  dtype:  {output.get('dtype') if isinstance(output, dict) else '?'}")


@app.command()
def bench(
    tasks: str = typer.Option(
        "", "--tasks", "-t", help="Comma-separated task ids (default: all registered)"
    ),
    models: str = typer.Option("all", "--models", "-m", help="'all' or comma-separated model ids"),
    modalities: str = typer.Option(
        "", "--modalities", help="Comma-separated modalities to benchmark (e.g. eeg,fmri)"
    ),
    device: str = typer.Option("auto", "--device", "-d", help="cpu | mps | cuda[:N] | auto"),
    output: Path = typer.Option(
        Path("leaderboard.json"), "--output", "-o", help="Leaderboard JSON path"
    ),
    json_out: bool = typer.Option(False, "--json", help="Print leaderboard JSON to stdout"),
) -> None:
    """Run frozen-embedding probes over benchmark tasks and write leaderboard.json."""
    try:
        from obrian.benchmark.bench import LeaderboardRunner

        task_list = [t.strip() for t in tasks.split(",") if t.strip()] or None
        model_list = (
            "all"
            if models.strip() == "all"
            else [m.strip() for m in models.split(",") if m.strip()]
        )
        modality_list = [x.strip() for x in modalities.split(",") if x.strip()] or None
        runtime = _runtime()
        board = LeaderboardRunner(
            runtime,
            tasks=task_list,
            models=model_list,
            modalities=modality_list,
            device=device,
        ).run()
    except OpenBrainError as e:
        _fail(e)
    except Exception as e:
        _fail(OpenBrainError(f"Benchmark run failed: {e}"))
    if json_out:
        console.print_json(json.dumps(board.to_dict()))
    else:
        board.save(output)
        top = board.rankings()["overall"][:10]
        console.print(f"[green]leaderboard[/green] {len(board.models)} models -> {output}")
        for i, row in enumerate(top, 1):
            console.print(f"  {i:>2}. {row['model']:<28} avg-rank {row['avg_rank']:.2f}")


@app.command()
def probe(
    model: str = typer.Argument(..., help="Model id"),
    labels: Path = typer.Option(..., "--labels", "-l", help="CSV with path,label[,subject] rows"),
    modality: str | None = typer.Option(None, "--modality", "-m", help="Override modality"),
    device: str = typer.Option("auto", "--device", "-d", help="cpu | mps | cuda[:N] | auto"),
    batch_size: int = typer.Option(8, "--batch-size", help="Encode batch size"),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Write the probe report JSON here"
    ),
    json_out: bool = typer.Option(False, "--json", help="Machine-readable output"),
) -> None:
    """Train a downstream probe on YOUR labelled recordings.

    The model stays frozen — embeddings feed a linear probe, evaluated with
    the benchmark lab's honest split protocol: cross-subject folds when
    subjects are given, per-subject within-subject where feasible, and
    pooled-mixed for reference only (subjects leak across train/test).
    """
    try:
        import sklearn  # noqa: F401
    except ImportError:
        from obrian.core.release import install_hint

        _fail(OpenBrainError(f"Probing requires scikit-learn. {install_hint('benchmark')}"))
    from obrian.benchmark.userprobe import read_probe_csv, run_probe

    try:
        rows = read_probe_csv(labels)
    except OpenBrainError as e:
        _fail(e)
    runtime = _runtime()
    try:
        handle = runtime.load(model, device=device)
        try:
            report = run_probe(
                handle, rows, modality=modality, base_dir=labels.parent, batch_size=batch_size
            )
        finally:
            runtime.unload(model)
    except OpenBrainError as e:
        _fail(e)
    report["model"] = model
    report["labels_csv"] = str(labels)
    if output is not None:
        output.write_text(json.dumps(report, indent=2))
        console.print(f"[green]saved[/green] {output}")
    if json_out:
        console.print_json(json.dumps(report))
        return
    console.print(
        f"[green]probe[/green] {model}: {report['n_samples']} recordings, "
        f"{report['n_classes']} classes, {report['n_subjects']} subjects, "
        f"embedding dim {report['embedding_dim']}"
    )
    table = Table("SPLIT", "ACCURACY", "BALANCED ACC", "N")
    for split, metrics in report["splits"].items():
        table.add_row(
            split,
            f"{metrics['accuracy']:.3f}",
            f"{metrics['balanced_accuracy']:.3f}",
            str(metrics["n_splits"]),
        )
    console.print(table)
    if "pooled-mixed" in report["splits"]:
        console.print(
            "[dim]pooled-mixed leaks subjects across train/test — reference only, "
            "never a ranking metric[/dim]"
        )


@app.command()
def leaderboard(
    labels: Path = typer.Option(..., "--labels", "-l", help="CSV with path,label[,subject] rows"),
    models: str | None = typer.Option(
        None,
        "--models",
        help="Comma-separated model ids (default: inference-verified for the modality)",
    ),
    verified: bool = typer.Option(
        False, "--verified", help="Sweep every inference-verified model matching the modality"
    ),
    modality: str | None = typer.Option(None, "--modality", "-m", help="Override modality"),
    device: str = typer.Option("auto", "--device", "-d", help="cpu | mps | cuda[:N] | auto"),
    batch_size: int = typer.Option(8, "--batch-size", help="Encode batch size"),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Write the leaderboard JSON here"
    ),
    markdown: Path | None = typer.Option(
        None, "--markdown", help="Write the paste-ready markdown table here"
    ),
) -> None:
    """Sweep models over YOUR labelled recordings into one leaderboard.

    Same frozen-embedding probe, same splits, same data for every model —
    the cross-model comparison. Models that fail to load or encode are
    leaderboard rows with the failure reason, never silent omissions.
    Ranking follows the board's convention: cross-subject balanced accuracy
    headline, pooled-mixed never a ranking metric.
    """
    try:
        import sklearn  # noqa: F401
    except ImportError:
        from obrian.core.release import install_hint

        _fail(OpenBrainError(f"Probing requires scikit-learn. {install_hint('benchmark')}"))
    from obrian.benchmark.sweep import render_markdown, sweep_models
    from obrian.benchmark.userprobe import read_probe_csv

    try:
        rows = read_probe_csv(labels)
    except OpenBrainError as e:
        _fail(e)
    if models:
        model_list = [m.strip() for m in models.split(",") if m.strip()]
    elif verified or not models:
        model_list = _verified_models_for(modality)
        if not model_list:
            _fail(OpenBrainError("No inference-verified models match — pass --models explicitly."))
    if not model_list:
        _fail(OpenBrainError("Pass --models or --verified."))
    runtime = _runtime()
    board = sweep_models(
        runtime,
        rows,
        model_list,
        task_id=labels.stem,
        modality=modality,
        base_dir=labels.parent,
        device=device,
        batch_size=batch_size,
        on_progress=lambda m, i, n: console.print(f"  [{i + 1}/{n}] {m}"),
    )
    board_dict = board.to_dict()
    if output is not None:
        output.write_text(json.dumps(board_dict, indent=2) + "\n")
        console.print(f"[green]saved[/green] {output}")
    md = render_markdown(board_dict, labels.name)
    if markdown is not None:
        markdown.write_text(md)
        console.print(f"[green]saved[/green] {markdown}")
    console.print()
    # console rendering of the overall ranking
    overall = (board_dict.get("rankings") or {}).get("overall") or []
    table = Table("RANK", "MODEL", "AVG RANK", "TOP-5", "TASKS")
    for entry in overall:
        table.add_row(
            str(overall.index(entry) + 1),
            entry["model"],
            f"{entry['avg_rank']:.2f}",
            str(entry["top5_count"]),
            str(entry["n_tasks_ranked"]),
        )
    console.print(table)
    failed = [
        (mid, t.get("error"))
        for mid, m in (board_dict.get("models") or {}).items()
        for t in (m.get("tasks") or {}).values()
        if t.get("error")
    ]
    for mid, err in failed:
        console.print(f"  [yellow]failed[/yellow] {mid}: {err}")


def _verified_models_for(modality: str | None) -> list[str]:
    """Registry ids inference-verified for the modality (or any, if unset)."""
    out = []
    for m in Registry().search(None):
        for mod, v in (m.verification or {}).items():
            if v.inference_verified and (modality is None or mod == modality):
                out.append(m.id)
                break
    return sorted(set(out))


@app.command("bench-merge")
def bench_merge(
    inputs: list[Path] = typer.Argument(..., help="Partial leaderboard JSON files to merge"),
    output: Path = typer.Option(
        Path("leaderboard.json"), "--output", "-o", help="Merged leaderboard JSON path"
    ),
) -> None:
    """Merge partial leaderboard JSONs (e.g. per-modality CI legs) into one."""
    try:
        import json as _json

        from obrian.benchmark.leaderboard import merge_boards

        parts = [_json.loads(p.read_text()) for p in inputs]
        merged = merge_boards(parts)
    except OpenBrainError as e:
        _fail(e)
    except Exception as e:
        _fail(OpenBrainError(f"Leaderboard merge failed: {e}"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_json.dumps(merged, indent=2) + "\n")
    n_models = len(merged.get("models") or {})
    n_tasks = len(merged.get("tasks") or {})
    console.print(
        f"[green]leaderboard[/green] merged {len(parts)} parts "
        f"({n_models} models, {n_tasks} tasks) -> {output}"
    )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address"),
    port: int = typer.Option(11435, "--port", "-p", help="Port"),
    allow_remote: bool = typer.Option(
        False, "--allow-remote", help="Allow binding to a non-loopback address"
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", envvar="OBRIAN_API_KEY", help="Require Bearer/X-API-Key auth"
    ),
    allow_insecure_remote: bool = typer.Option(
        False,
        "--allow-insecure-remote",
        help="INSECURE: permit remote bind without an API key (development only)",
    ),
    input_dir: list[Path] | None = typer.Option(
        None, "--input-dir", help="Allowed recording directories (default: cwd; repeatable)"
    ),
) -> None:
    """Start the local REST API server (127.0.0.1:11435 by default)."""
    try:
        import uvicorn

        from obrian.api.app import create_app
    except ImportError:
        _fail(OpenBrainError(f"Serving requires the 'serve' extra. {install_hint('serve')}"))
    import ipaddress

    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        is_loopback = host == "localhost"
    if not is_loopback and not allow_remote:
        _fail(
            OpenBrainError(
                f"Refusing to bind '{host}': non-loopback access requires "
                "--allow-remote (and --api-key is strongly recommended)."
            )
        )
    if not is_loopback and not api_key and not allow_insecure_remote:
        _fail(
            OpenBrainError(
                "Remote bind requires --api-key. For unauthenticated "
                "development access pass --allow-insecure-remote explicitly."
            )
        )
    if not is_loopback and not api_key:
        console.print(
            "[bold red]WARNING:[/bold red] remote bind WITHOUT authentication — "
            "any host that can reach this port has full API access."
        )
    dirs = [Path(d) for d in (input_dir or [Path.cwd()])]
    console.print(f"OBrian API on http://{host}:{port}")
    console.print(f"  input dirs: {', '.join(str(d) for d in dirs)}")
    uvicorn.run(
        create_app(allowed_input_dirs=dirs, api_key=api_key),
        host=host,
        port=port,
    )


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return f"{n} B"


if __name__ == "__main__":
    app()
