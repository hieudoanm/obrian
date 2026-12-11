"""Dev launcher — runs OBrian Desktop and restarts it on source changes.

Usage: ``uv run python scripts/dev.py`` (or ``make dev``).

Watches ``src/obrian_desktop`` for ``.py``/``.qml`` changes and relaunches the app.
The app is killed and restarted — Qt apps can't hot-reload Python modules.
"""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

from watchfiles import run_process

ROOT = Path(__file__).resolve().parents[1]
WATCH = ROOT / "src" / "obrian_desktop"
COMMAND = shlex.join([sys.executable, "-m", "obrian_desktop"])


def main() -> int:
    print(f"[dev] watching {WATCH} — Ctrl+C to stop")
    print(f"[dev] command: {COMMAND}")
    run_process(
        WATCH,
        target=COMMAND,
        target_type="command",
        watch_filter=lambda _change, path: Path(path).suffix in {".py", ".qml"},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
