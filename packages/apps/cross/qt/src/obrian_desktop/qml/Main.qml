import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "components"
import "components/shell"
import "pages"

ApplicationWindow {
    id: win
    width: 1280
    height: 800
    minimumWidth: 720
    minimumHeight: 520
    visible: true
    title: "OBrian Desktop"
    color: theme.bg

    property bool sidebarCollapsed: false

    // -- layout ----------------------------------------------------------------

    RowLayout {
        anchors.fill: parent
        spacing: 0

        Sidebar {
            collapsed: win.sidebarCollapsed
            onCollapseToggled: win.sidebarCollapsed = !win.sidebarCollapsed
        }

        // Content column
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            StackLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                currentIndex: ["overview", "models", "recordings", "datasets", "workbench", "live", "bench", "studio", "projects", "experiments", "tasks", "settings"].indexOf(app.currentPage)

                OverviewPage {}
                ModelsPage {}
                RecordingsPage {}
                DatasetsPage {}
                WorkbenchPage {}
                LivePage {}
                BenchPage {}
                StudioPage {}
                ProjectsPage {}
                ExperimentsPage {}
                TasksPage {}
                SettingsPage {}
            }

            StatusBar {}
        }
    }

    // -- dialogs -----------------------------------------------------------------

    AppMessageDialog {}
    RecordingShellDialogs {}
    PageShellDialogs {}

    // -- startup splash ---------------------------------------------------------
    SplashScreen {}
}
