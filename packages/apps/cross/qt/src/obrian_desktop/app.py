"""Application entry point — QML shell over the obrian SDK."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QGuiApplication, QIcon
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuickControls2 import QQuickStyle

import obrian_desktop  # noqa: F401  (ensures package import sanity)
from obrian_desktop.controllers.app_controller import AppController
from obrian_desktop.controllers.bench import BenchController
from obrian_desktop.controllers.datasets import DatasetsController
from obrian_desktop.controllers.experiments import ExperimentsController
from obrian_desktop.controllers.live import LiveController
from obrian_desktop.controllers.models import ModelsController
from obrian_desktop.controllers.overview import OverviewController
from obrian_desktop.controllers.projects import ProjectsController
from obrian_desktop.controllers.recordings import RecordingsController
from obrian_desktop.controllers.settings import SettingsController
from obrian_desktop.controllers.studio import StudioController
from obrian_desktop.controllers.tasks import TasksController
from obrian_desktop.controllers.theme import Theme
from obrian_desktop.controllers.workbench import WorkbenchController
from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.sdk import DesktopSDK
from obrian_desktop.core.state import DesktopState
from obrian_desktop.core.workers import TaskManager

QML_DIR = Path(__file__).parent / "qml"
ICONS_DIR = Path(__file__).parent / "resources" / "icons"


def make_context(state: DesktopState | None = None) -> DesktopContext:
    state = state or DesktopState()
    tasks = TaskManager()
    sdk = DesktopSDK(tasks)
    return DesktopContext(sdk=sdk, state=state, tasks=tasks, window=None)  # type: ignore[arg-type]


def build_engine(ctx: DesktopContext) -> tuple[QQmlApplicationEngine, dict[str, object]]:
    """Construct controllers + QML engine. Separated for tests."""
    theme = Theme(ctx.state.settings.theme)
    app_ctl = AppController(ctx, theme)
    recordings_ctl = RecordingsController(ctx)
    controllers = {
        "app": app_ctl,
        "theme": theme,
        "overviewCtl": OverviewController(ctx),
        "modelsCtl": ModelsController(ctx),
        "recordingsCtl": recordings_ctl,
        "datasetsCtl": DatasetsController(ctx),
        "workbenchCtl": WorkbenchController(ctx),
        "benchCtl": BenchController(ctx),
        "liveCtl": LiveController(ctx),
        "studioCtl": StudioController(ctx),
        "projectsCtl": ProjectsController(ctx),
        "experimentsCtl": ExperimentsController(ctx),
        "settingsCtl": SettingsController(ctx, theme),
        "tasksCtl": TasksController(ctx),
        # Granular recordings controllers for the split QML components.
        **recordings_ctl.context_properties(),
    }

    # Page controllers reachable as ctx.ctl_<page> for navigate()/bootstrap refresh.
    ctx.ctl_overview = controllers["overviewCtl"]  # type: ignore[attr-defined]
    ctx.ctl_models = controllers["modelsCtl"]  # type: ignore[attr-defined]
    ctx.ctl_recordings = controllers["recordingsCtl"]  # type: ignore[attr-defined]
    ctx.ctl_datasets = controllers["datasetsCtl"]  # type: ignore[attr-defined]
    ctx.ctl_workbench = controllers["workbenchCtl"]  # type: ignore[attr-defined]
    ctx.ctl_bench = controllers["benchCtl"]  # type: ignore[attr-defined]
    ctx.ctl_live = controllers["liveCtl"]  # type: ignore[attr-defined]
    ctx.ctl_studio = controllers["studioCtl"]  # type: ignore[attr-defined]
    ctx.ctl_projects = controllers["projectsCtl"]  # type: ignore[attr-defined]
    ctx.ctl_experiments = controllers["experimentsCtl"]  # type: ignore[attr-defined]
    ctx.ctl_settings = controllers["settingsCtl"]  # type: ignore[attr-defined]
    ctx.ctl_tasks = controllers["tasksCtl"]  # type: ignore[attr-defined]

    # Context callbacks used by controllers / pages.
    ctx.navigate = app_ctl.navigate
    ctx.set_status = app_ctl.setStatus
    ctx.open_import_dialog = controllers["recordingsCtl"].requestImport  # type: ignore[attr-defined]
    ctx.open_new_experiment = controllers["experimentsCtl"].openWizard  # type: ignore[attr-defined]

    engine = QQmlApplicationEngine()
    props = engine.rootContext()
    for name, obj in controllers.items():
        props.setContextProperty(name, obj)
    props.setContextProperty("iconBase", QUrl.fromLocalFile(str(ICONS_DIR) + "/").toString())

    engine.load(QUrl.fromLocalFile(str(QML_DIR / "Main.qml")))
    return engine, controllers


def run(argv: list[str] | None = None) -> int:
    QQuickStyle.setStyle("Basic")
    app = QGuiApplication.instance() or QGuiApplication(sys.argv if argv is None else argv)
    app.setApplicationName("OBrian Desktop")
    app.setOrganizationName("OBrian")

    logo = Path(__file__).parent / "resources" / "logo.png"
    if logo.exists():
        app.setWindowIcon(QIcon(str(logo)))

    ctx = make_context()

    # Let Ctrl+C / watchfiles SIGINT exit the event loop cleanly.
    import signal

    def _sigint(_signum, _frame):
        app.quit()

    signal.signal(signal.SIGINT, _sigint)

    engine, controllers = build_engine(ctx)
    if not engine.rootObjects():
        return 1

    # First-run: seed synthetic example recordings so the library isn't empty.
    from obrian_desktop.core.examples import seed_example_recordings

    seed_example_recordings(ctx.state)

    # Warm the SDK off-thread; the QML splash stays up until `app.ready`.
    app_ctl = controllers["app"]
    app_ctl.bootstrap()  # type: ignore[attr-defined]

    code = app.exec()
    # Cooperative shutdown: cancel tasks (bounded wait), release model pins.
    ctx.tasks.shutdown()  # type: ignore[union-attr]
    ctx.models.shutdown()  # type: ignore[union-attr]
    # Destroy the engine (scene + context properties) while the Python
    # controllers are still alive, so QML bindings never re-evaluate
    # against null objects during interpreter shutdown.
    import shiboken6

    shiboken6.delete(engine)
    app.processEvents()
    return code
