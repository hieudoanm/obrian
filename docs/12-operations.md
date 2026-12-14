# 12 — Operations

Runtime configuration, state, security posture, licences and troubleshooting for operators and support.

## State root: `~/.obrian` (`OBRIAN_HOME` override)

| Path | Written by | Contents |
| --- | --- | --- |
| `config.yaml` | reserved | path reserved by `Config.config_file`; runtime settings are env/arg-driven today (`OBRIAN_HOME`, `OBRIAN_DEVICE`, `OBRIAN_API_URL`, `OBRIAN_TIMEOUT`) |
| `models/<id>/` | `ModelManager.pull` | `manifest.yaml` snapshot, `metadata.json` (version/license/`checkpoint_sha256`), `checkpoints/<artifact>/` weights; `models/registry.json` is the local registry cache |
| `cache/`, `logs/` | `Config.ensure_dirs` | reserved |
| `results/` | `BrainRuntime` / CLI `--output` | run outputs with provenance records |
| `runtime-state.json` | `ModelManager` | `{"loaded": [{model, device, pid}]}` — pid-tagged so stale entries are detected |
| `desktop/state.db` | `obrian-desktop` | recordings library, annotations, datasets, task history, activity log, settings — SQLite with versioned migrations; see `05-data-model.md` |

All paths resolve through `obrian.core.config.Config`; tests must set `OBRIAN_HOME` to a tmp dir (legacy `OPEN_BRAIN_HOME` also honoured). Custom manifests are added via `Registry(extra_dirs)` — there is no fixed user-manifests directory.

## Model lifecycle ops

- `obrian pull <model>` is transactional (temp dir → verify hashes → rename); `obrian ps` lists loaded models with pid; `obrian rm <model>` removes checkpoints.
- `ModelHandle` refcounting: `with runtime.model(...) as m:` unloads on last exit; `runtime-state.json` tracks which pids hold which model.
- `obrian inspect <model>` prints metadata-only reports (no weight load).

## `obrian serve` security posture

- Binds `127.0.0.1` by default; a non-loopback `--host` requires `--allow-remote` **and** `--api-key` (`--allow-insecure-remote` exists for unauthenticated development only and prints a loud warning).
- API key auth via `--api-key` / `OBRIAN_API_KEY` (Bearer or X-API-Key); input paths restricted to `--input-dir` allowlist dirs (default: cwd); request bodies capped at 10 MB; every response carries `request_id` for log correlation.
- Errors surface as `OpenBrainError` subclasses → HTTP 400 with actionable messages; tracebacks are never leaked to API/CLI users.

## Licences & data governance

- Code is MIT (`LICENSE`); each manifest declares `license` metadata (`LicenseInfo`) surfaced via `obrian show` and the desktop Models page.
- Model weights carry their own terms (e.g. some research-only/non-commercial upstream licences) — OBrian redistributes pointers/hashes, not weights; pulls go to the user's `checkpoints/`.
- Recordings and annotations are local-only: the desktop app stores paths, never copies signal data; annotations live in `desktop/state.db`. Nothing is uploaded.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `obrian` not found | `uv tool install 'obrian[...]'` or run inside `packages/libs/obrian` with `uv run` |
| Model fails to load | `obrian show <model>` → requirements vs installed extras; `obrian inspect` for metadata; device via `obrian version`/runtime logs |
| `torch`/`mne` import errors | missing extras — reinstall with `models` (+ family extra) |
| Desktop won't start on Linux | install Qt runtime libs (`libegl1`, `libgl1`, `libxkbcommon`, `libdbus`) — same set as `ci-desktop.yaml` |
| Stale "loaded" models | `runtime-state.json` is pid-tagged; restart clears entries from dead pids |
| QML warnings in tests | run with `QT_QPA_PLATFORM=offscreen`; check `build_engine(ctx)` context props are all set |
| Coverage gate fails | lib gate excludes `vendor/`+`models/adapters/`; desktop gate is 80%; landing gate is 90% |

## Support channels

Repo issues on GitHub; `RELEASE.md` for the published package description; `packages/*/README.md` + `docs/` for authoritative behaviour.
