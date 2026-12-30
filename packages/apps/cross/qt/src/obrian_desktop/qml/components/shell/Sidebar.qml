import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import ".."

// Sidebar — brand toggle, primary nav, settings entry. Collapses to icons.
Rectangle {
    id: side
    property bool collapsed: false
    signal collapseToggled()

    Layout.fillHeight: true
    Layout.preferredWidth: collapsed ? 64 : 208
    color: theme.sidebar_bg
    clip: true

    Behavior on Layout.preferredWidth { NumberAnimation { duration: 160; easing.type: Easing.OutCubic } }

    ColumnLayout {
        anchors.fill: parent
        anchors.topMargin: 12
        anchors.bottomMargin: 12
        spacing: 4

        // Collapse toggle — brain icon + OBrian label
        Item {
            Layout.fillWidth: true
            Layout.preferredHeight: 40
            Rectangle {
                anchors.fill: parent
                anchors.leftMargin: side.collapsed ? 12 : 10
                anchors.rightMargin: 10
                radius: 7
                color: toggleArea.containsMouse ? theme.hover : "transparent"
                border.color: toggleArea.containsMouse ? theme.hover : "transparent"

                Row {
                    anchors.centerIn: parent
                    spacing: 10
                    visible: !side.collapsed
                    Icon { name: "brain"; iconSize: 18; color: theme.accent }
                    Text {
                        text: "OBrian"
                        color: theme.text
                        font.pixelSize: 15
                        font.weight: Font.Bold
                        font.letterSpacing: 0.3
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }
                Icon {
                    visible: side.collapsed
                    anchors.centerIn: parent
                    name: "brain"
                    iconSize: 20
                    color: theme.accent
                }
            }
            MouseArea {
                id: toggleArea
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: side.collapseToggled()
                ToolTip.visible: containsMouse && side.collapsed
                ToolTip.text: side.collapsed ? "Expand sidebar" : "Collapse sidebar"
                ToolTip.delay: 400
            }
        }

        Item { Layout.preferredHeight: 8 }

        // Nav items
        Repeater {
            model: [
                { key: "overview", icon: "overview", label: "Overview" },
                { key: "models", icon: "models", label: "Models" },
                { key: "recordings", icon: "recordings", label: "Recordings" },
                { key: "datasets", icon: "datasets", label: "Datasets" },
                { key: "workbench", icon: "workbench", label: "Workbench" },
                { key: "live", icon: "recordings", label: "Live" },
                { key: "bench", icon: "experiments", label: "Benchmark" },
                { key: "studio", icon: "studio", label: "Studio" },
                { key: "projects", icon: "projects", label: "Projects" },
                { key: "experiments", icon: "experiments", label: "Experiments" },
                { key: "tasks", icon: "tasks", label: "Tasks" }
            ]
            delegate: NavButton {
                Layout.fillWidth: true
                Layout.leftMargin: side.collapsed ? 12 : 10
                Layout.rightMargin: 10
                Layout.preferredHeight: 38
                navKey: modelData.key
                iconName: modelData.icon
                label: modelData.label
                active: app.currentPage === modelData.key
                collapsed: side.collapsed
            }
        }

        Item { Layout.fillHeight: true }

        NavButton {
            Layout.fillWidth: true
            Layout.leftMargin: side.collapsed ? 12 : 10
            Layout.rightMargin: 10
            Layout.preferredHeight: 38
            navKey: "settings"
            iconName: "settings"
            label: "Settings"
            active: app.currentPage === "settings"
            collapsed: side.collapsed
        }
    }
}
